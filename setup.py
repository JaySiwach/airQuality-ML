# setup.py
#-----------------
# This file uses setuptools to package your Python project.


from setuptools import setup, find_packages


# 1. READ REQUIREMENTS
# This block opens your 'requirements.txt' file, reads every line, 
# and stores them in a list called 'requirements'. 
# This automates dependency management so you don't have to 
# manually type every library name inside this script.
with open("requirements.txt") as f:
    requirements = f.read().splitlines()


# 2. CONFIGURE THE PACKAGE
setup(
    # The name of your package as it will appear on PyPI or in 'pip list'
    name="airQuality-ML",
    
    # The current version of your project (standard Semantic Versioning)
    version="0.1",
    
    # Metadata identifying you as the creator
    author="Apoorv Sahu Jay Siwach",
    
    # find_packages() automatically detects all folders containing an 
    # '__init__.py' file and treats them as sub-packages to be included.
    packages=find_packages(),
    
    # Tells pip which external libraries (from your list above) must 
    # be installed for this project to function.
    install_requires = requirements,
)
