import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="DLforSTEM",
    version="0.1.0-alpha",
    author="Xiang Chen",
    author_email="auroracx0128@gmail.com",
    description="Deep learning pipelines for feature segmentation on microscopy images.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Aurora-Xiang/DL-for-Image-Analysis",
    packages=setuptools.find_packages(),
    package_data={},
    include_package_data=True,
    license='MIT',
    python_requires='>=3.7',
)