# src\custom_exception_2.py
#------------------------------
# Custom exceptions provide the exact File Name and Line Number where a failure occurred


import traceback # Import the traceback module to get detailed error information
import sys # Import sys to access exception info


# 1. DEFINE CUSTOM EXCEPTION CLASS
# Inheriting from the base 'Exception' class allows us to use this 
# inside 'raise' statements and 'try-except' blocks.
class CustomException(Exception):


    def __init__(self, error_message, error_detail:sys):
        # Call the parent Exception class with the original message that is used super()
        super().__init__(error_message)
        
        # Call our helper method to generate a richer, more detailed message
        self.error_message = self.get_detailed_error_message(error_message, error_detail)


    # 2. EXTRACT ERROR METADATA
    # @staticmethod-> we don't need show to create custom exception 
    @staticmethod
    def get_detailed_error_message(error_message , error_detail:sys):
        # sys.exc_info() returns three values: (type, value, traceback)
        # We use '_' to ignore the first two and keep 'exc_tb' (the traceback object)
        _, _, exc_tb = traceback.sys.exc_info()


        # Extract the specific filename where the error happened
        file_name = exc_tb.tb_frame.f_code.co_filename
        
        # Extract the exact line number where the code crashed
        line_number = exc_tb.tb_lineno


        # Return a formatted string that tells us exactly WHERE and WHAT the error is
        return f"Error in {file_name} , line {line_number} : {error_message}"
    
    # 3. STRING REPRESENTATION
    # This ensures that when you 'print(e)' or log the exception, 
    # it displays our custom formatted message instead of the default one.
    def __str__(self):
        return self.error_message
