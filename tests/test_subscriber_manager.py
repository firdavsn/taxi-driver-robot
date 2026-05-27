import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from project.dashboard.subscriber_manager import SubscriberManager


class FakeSub:
    def __init__(self): self.destroyed = False
    def destroy(self): self.destroyed = True


class FakePubInfo:
    def __init__(self, durability='VOLATILE', reliability='RELIABLE'):
        # mimic rclpy publisher_info QoS shape; only the attrs we read
        class QoS: pass
        self.qos_profile = QoS()
        self.qos_profile.durability = durability
        self.qos_profile.reliability = reliability


class FakeNode:
    def __init__(self):
        self.subs_created = []
        self.pub_infos: dict[str, list] = {}
        self.gtt_call_count = 0
    def create_subscription(self, msg_type, topic, cb, qos):
        s = FakeSub()
        self.subs_created.append((topic, qos, s))
        return s
    def get_publishers_info_by_topic(self, topic):
        return self.pub_infos.get(topic, [])
    def get_topic_names_and_types(self):
        self.gtt_call_count += 1
        return [(t, ['std_msgs/msg/Bool']) for t in self.pub_infos]


def test_first_sub_creates_subscription():
    node = FakeNode(); node.pub_infos['/odom'] = [FakePubInfo()]
    sm = SubscriberManager(node, on_msg=lambda *a: None, test_mode=True)
    sm.sub('c1', '/odom')
    sm.process_pending()
    assert any(t == '/odom' for t, _, _ in node.subs_created)


def test_second_sub_same_client_topic_no_new_subscription():
    node = FakeNode(); node.pub_infos['/odom'] = [FakePubInfo()]
    sm = SubscriberManager(node, on_msg=lambda *a: None, test_mode=True)
    sm.sub('c1', '/odom'); sm.process_pending()
    sm.sub('c1', '/odom'); sm.process_pending()  # idempotent
    sub_count = sum(1 for t, _, _ in node.subs_created if t == '/odom')
    assert sub_count == 1


def test_unsub_zero_refcount_starts_grace_then_destroys():
    node = FakeNode(); node.pub_infos['/scan'] = [FakePubInfo()]
    sm = SubscriberManager(node, on_msg=lambda *a: None, grace_s=30.0, test_mode=True)
    sm.sub('c1', '/scan'); sm.process_pending()
    sm.unsub('c1', '/scan'); sm.process_pending()
    # within grace: still alive
    sm.cleanup_grace(now=10.0)
    sub = next(s for t, _, s in node.subs_created if t == '/scan')
    assert sub.destroyed is False
    # after grace: destroyed
    sm.cleanup_grace(now=10.0 + 31.0)
    assert sub.destroyed is True


def test_qos_match_latched_publisher():
    node = FakeNode()
    node.pub_infos['/path'] = [FakePubInfo(durability='TRANSIENT_LOCAL')]
    sm = SubscriberManager(node, on_msg=lambda *a: None, test_mode=True)
    sm.sub('c1', '/path'); sm.process_pending()
    _, qos, _ = next((t, q, s) for t, q, s in node.subs_created if t == '/path')
    assert qos.durability == 'TRANSIENT_LOCAL'


def test_resub_within_grace_cancels_teardown():
    node = FakeNode(); node.pub_infos['/scan'] = [FakePubInfo()]
    sm = SubscriberManager(node, on_msg=lambda *a: None, grace_s=30.0, test_mode=True)
    sm.sub('c1', '/scan'); sm.process_pending()
    sm.unsub('c1', '/scan'); sm.process_pending()
    sm.sub('c1', '/scan'); sm.process_pending()
    sm.cleanup_grace(now=1000.0)
    sub = next(s for t, _, s in node.subs_created if t == '/scan')
    assert sub.destroyed is False


def test_idempotent_resub_same_client_id():
    """Reconnect: same client_id resends same subs, no ref count drift."""
    node = FakeNode(); node.pub_infos['/odom'] = [FakePubInfo()]
    sm = SubscriberManager(node, on_msg=lambda *a: None, test_mode=True)
    for _ in range(5):
        sm.sub('c1', '/odom'); sm.process_pending()
    sm.unsub('c1', '/odom'); sm.process_pending()
    sm.cleanup_grace(now=1000.0)
    sub = next(s for t, _, s in node.subs_created if t == '/odom')
    assert sub.destroyed is True  # refcount went to 0, grace expired


# --- rev 1 additions ---

def test_sub_before_publisher_attaches_when_publisher_arrives():
    """Client subscribes before any publisher exists; sub must auto-attach when one shows up."""
    node = FakeNode()  # no pub_infos yet
    sm = SubscriberManager(node, on_msg=lambda *a: None, test_mode=True)
    sm.sub('c1', '/late'); sm.process_pending()
    assert len(node.subs_created) == 0   # not attached yet
    # publisher appears
    node.pub_infos['/late'] = [FakePubInfo()]
    sm.retry_pending_attach()
    assert any(t == '/late' for t, _, _ in node.subs_created)


def test_elapsed_monotonic_increasing():
    import time
    node = FakeNode()
    sm = SubscriberManager(node, on_msg=lambda *a: None, test_mode=True)
    e1 = sm.elapsed(); time.sleep(0.01); e2 = sm.elapsed()
    assert e2 > e1 and e1 >= 0.0


def test_msg_class_resolved_per_sub_not_per_message():
    """Spec budget: _on_topic_msg must NOT call get_topic_names_and_types per msg."""
    node = FakeNode(); node.pub_infos['/odom'] = [FakePubInfo()]
    sm = SubscriberManager(node, on_msg=lambda *a: None, test_mode=True)
    sm.sub('c1', '/odom'); sm.process_pending()
    # FakeNode counts get_topic_names_and_types calls
    before = node.gtt_call_count
    # simulate 100 inbound messages
    for _ in range(100):
        sm.msg_type_for('/odom')  # cache hit, no graph query
    after = node.gtt_call_count
    assert after - before <= 1   # at most one resolution per topic
