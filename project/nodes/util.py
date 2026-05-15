class MarkerType(Enum):
    ...
    
@dataclass
class MarkerConfig:
    id: int
    stamp: rclpy.time.Time
    frame_id: str
    name: str
    type: MarkerType
    fields: dict[str, Any]

class MarkersCreator:
    def __init__(self, node):
        self.node = node
        self.markers = []
        
    def create_markers(self, configs: list[MarkerConfig]) -> Marker:
        marker = Marker()
        marker.header.stamp = config.stamp.to_msg()
        marker.header.frame_id = config.frame_id
        marker.ns = config.name
        marker.id = config.id

        self.markers.append(marker)
        return marker

    def _create_path(self, marker: Marker, fields: dict[str, Any]) -> None: