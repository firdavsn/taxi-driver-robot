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
    package_data={package_name: ['dashboard/templates/*.html']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robot',
    maintainer_email='robot@terminator.local',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'encoder      = project.drivesystem.encoder:main',
            'wheelcontrol = project.drivesystem.wheelcontrol:main',
            'wheelcontrolplus = project.drivesystem.wheelcontrolplus:main',
            'odometry     = project.drivesystem.odometry:main',
            'autodrive    = project.drivesystem.autodrive:main',
            'localize     = project.drivesystem.localize:main',
            'planner      = project.drivesystem.planner_node:main',
            'vel_vs_pwm   = project.scripts.vel_vs_pwm:main',
            'dashboard = project.dashboard.server:main',
            'plotwheeldata = project.scripts.plotwheeldata:main',
            'driver = project.drivesystem.driver:main',
            'gyro = project.drivesystem.gyro:main',
            'trajopt_node = project.planning.trajopt.trajopt_node:main',
        ],
    },
)
