from setuptools import setup
import os
from glob import glob

package_name = 'worker_following'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ban2aru',
    maintainer_email='qorskfo1023@hanmail.net',
    description='Object tracking node using YOLOv8 and OSNet for Re-ID.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'tracking_node = worker_following.tracking_node:main',
            'person_follower_node = worker_following.person_follower_node:main'
        ],
    },
)