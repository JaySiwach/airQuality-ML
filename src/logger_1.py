# src\logger_1.py
#-----------------
#This file used to setup logging configuration for the project.
import logging # Import the logging library for logging messages
import os # Import os to handle file paths and directories
from datetime import datetime # Import datetime to create dynamic log filenames 


# 1. SETUP LOG DIRECTORY
# Define the folder name and create it if it doesn't already exist.
# 'exist_ok=True' prevents the code from crashing if the folder is already there.
LOGS_DIR = "logs"   
os.makedirs(LOGS_DIR, exist_ok=True)


# 2. GENERATE DYNAMIC FILENAME
# Creates a filename using the current date (e.g., log_2024-05-20.log).
# This ensures that logs are organized by day and don't overwrite each other.
LOG_FILE = os.path.join(LOGS_DIR, f"log_{datetime.now().strftime('%Y-%m-%d')}.log")


# 3. GLOBAL CONFIGURATION
# Configures how the logs look and where they go.
logging.basicConfig(
    filename=LOG_FILE,
    # Format: Timestamp - Severity Level (INFO/ERROR) - Your Message
    format='%(asctime)s - %(levelname)s - %(message)s',
    # Level INFO means it will capture INFO, WARNING, ERROR, and CRITICAL logs.
    level=logging.INFO
)


# 4. LOGGER FACTORY FUNCTION
# This allows you to get a unique logger for different files in your project.
# By passing '__name__', you'll know exactly which script generated the log.
def get_logger(name):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    return logger
