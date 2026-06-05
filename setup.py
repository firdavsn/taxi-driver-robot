from setuptools import find_packages, setup
from glob import glob

package_name = 'project'

# Create a mapping of other files to be copied in the src -> install
# build.  This is a list of tuples.  The first entry in the tuple is
# the install folder into which to place things.  The second entry is
# a list of files to place into that folder.
otherfiles = [
    ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ('share/' + package_name + '/urdf',   glob('urdf/*')),
    ('share/' + package_name + '/rviz',   glob('rviz/*')),
    ('share/' + package_name + '/cache',  glob('cache/*.prm.npz') + glob('cache/*.interior.npz')),
]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ] + otherfiles,
    package_data={package_name: ['dashboard/static/**/*']},
    install_requires=['setuptools', 'scipy', 'Pillow'],
    zip_safe=True,
    maintainer='robot',
    maintainer_email='robot@terminator.local',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
            'pytest-asyncio',
            'websockets',
        ],
    },
    entry_points={
        'console_scripts': [
            # nodes
            'wheelcontrol = project.nodes.wheelcontrol:main',
            'odometry     = project.nodes.odometry:main',
            'autodrive    = project.nodes.autodrive:main',
            'localize     = project.nodes.localize:main',
            'plan         = project.nodes.plan:main',
            'gyro         = project.nodes.gyro:main',
            'trajopt      = project.nodes.trajopt:main',
            'detect       = project.nodes.detect:main',
            'brain        = project.nodes.brain:main',

            # other
            'encoder       = project.lowlevel.encoder:main',
            'driver        = project.lowlevel.driver:main',
            'dashboard     = project.dashboard.server:main',
            'vel_vs_pwm    = project.scripts.vel_vs_pwm:main',
            'plotwheeldata = project.scripts.plotwheeldata:main',
            'build_map_cache = project.scripts.build_map_cache:main',
            'cache_taxi_locations = project.scripts.cache_taxi_locations:main',
        ],
    },
)
