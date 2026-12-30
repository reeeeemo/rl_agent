from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'rl_agent'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'models'), glob('models/*.*')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml'))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='reeeeemo',
    maintainer_email='robert@oxley.ca',
    description='wawa description',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'controller = agents.cmds_survey:main',  # change this to cmds_hover or cmds_survey
            'states = agents.states:main'
        ],
    },
)
