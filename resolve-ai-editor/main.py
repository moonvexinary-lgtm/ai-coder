"""Main entry point for the Resolve AI Editor application.

This module initializes and runs the GUI application.
It will:
- Load configuration
- Initialize core components
- Launch the main window
- Handle application lifecycle
"""

import sys
import os

# Add the current directory to the path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtWidgets import QApplication
from gui.main_window import MainWindow


def main():
    """Initialize and run the application."""
    # Create the Qt application
    app = QApplication(sys.argv)
    
    # Set application metadata
    app.setApplicationName("Resolve AI Auto-Editor")
    app.setOrganizationName("Resolve AI")
    
    # Create and show the main window
    window = MainWindow()
    window.show()
    
    # Run the application event loop
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
