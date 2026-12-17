import os
from setuptools import setup
from setuptools.dist import Distribution

class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True

assert os.path.exists("adbasfor/lib/BASFOR_conif.so"), "compile the shared library first"

setup(
    name="ADBASFOR",
    version="0.1",
    packages=["adbasfor", "adbasfor.lib"],
    package_data={"adbasfor.lib": ["BASFOR_conif.so"]},
    include_package_data=True,
    distclass=BinaryDistribution
)
