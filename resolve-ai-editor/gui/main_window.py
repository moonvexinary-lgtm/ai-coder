"""Main window module for the Resolve AI Editor GUI.

This module implements the main application window using PySide6.
It will provide:
- File/media import controls
- Processing status display
- Timeline visualization
- Edit preview and export options
"""

import sys
from PySide6.QtWidgets import (
    QMainWindow, 
    QWidget, 
    QVBoxLayout, 
    QLabel, 
    QPushButton,
    QProgressBar,
    QTextEdit,
    QFileDialog,
    QMessageBox
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont


class ProcessingWorker(QThread):
    """Worker thread for AI processing tasks."""
    progress = Signal(int)
    message = Signal(str)
    finished = Signal(bool)
    
    def __init__(self, media_path):
        super().__init__()
        self.media_path = media_path
        
    def run(self):
        """Run the processing pipeline."""
        try:
            self.message.emit(f"Starting analysis of: {self.media_path}")
            
            # Import core modules here to avoid circular imports
            from core.transcription import Transcriber
            from core.audio_events import AudioEventDetector
            from core.vision_analysis import VisionAnalyzer
            from core.llm_planner import LLMPlanner
            from core.edit_planner import EditPlanner
            
            # Step 1: Transcribe audio
            self.message.emit("Transcribing audio...")
            transcriber = Transcriber()
            transcription = transcriber.transcribe(self.media_path)
            self.progress.emit(25)
            
            # Step 2: Detect audio events
            self.message.emit("Detecting audio events...")
            audio_detector = AudioEventDetector()
            audio_events = audio_detector.detect_events(self.media_path)
            self.progress.emit(50)
            
            # Step 3: Analyze video frames
            self.message.emit("Analyzing video frames...")
            vision_analyzer = VisionAnalyzer()
            frame_analysis = vision_analyzer.analyze_video(self.media_path)
            self.progress.emit(75)
            
            # Step 4: Generate edit plan
            self.message.emit("Generating edit plan...")
            planner = LLMPlanner()
            edit_plan = planner.build_edit_plan(
                transcription=transcription,
                audio_events=audio_events,
                frame_analysis=frame_analysis
            )
            self.progress.emit(90)
            
            self.message.emit("Processing complete!")
            self.finished.emit(True)
            
        except Exception as e:
            self.message.emit(f"Error: {str(e)}")
            self.finished.emit(False)


class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        self.current_media = None
        self.worker = None
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle("Resolve AI Auto-Editor")
        self.setMinimumSize(800, 600)
        
        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Title label
        title = QLabel("AI-Powered Video Editing Assistant")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Import button
        self.import_btn = QPushButton("Import Media File")
        self.import_btn.clicked.connect(self.import_media)
        layout.addWidget(self.import_btn)
        
        # Current file label
        self.file_label = QLabel("No file loaded")
        self.file_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.file_label)
        
        # Process button
        self.process_btn = QPushButton("Analyze & Generate Edit Plan")
        self.process_btn.clicked.connect(self.process_media)
        self.process_btn.setEnabled(False)
        layout.addWidget(self.process_btn)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Status log
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText("Status messages will appear here...")
        self.log_text.setMaximumHeight(200)
        layout.addWidget(self.log_text)
        
        # Apply to Resolve button
        self.apply_btn = QPushButton("Apply Edits to DaVinci Resolve")
        self.apply_btn.clicked.connect(self.apply_edits)
        self.apply_btn.setEnabled(False)
        layout.addWidget(self.apply_btn)
        
        self.log_message("Application started. Import a media file to begin.")
        
    def log_message(self, message):
        """Add a message to the log."""
        self.log_text.append(message)
        
    def import_media(self):
        """Open file dialog to import media."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Media File",
            "",
            "Video Files (*.mp4 *.mov *.avi *.mkv);;All Files (*)"
        )
        
        if file_path:
            self.current_media = file_path
            self.file_label.setText(f"Loaded: {file_path}")
            self.process_btn.setEnabled(True)
            self.log_message(f"Imported: {file_path}")
            
    def process_media(self):
        """Start AI processing of the media file."""
        if not self.current_media:
            QMessageBox.warning(self, "No File", "Please import a media file first.")
            return
            
        self.process_btn.setEnabled(False)
        self.import_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Start worker thread
        self.worker = ProcessingWorker(self.current_media)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.message.connect(self.log_message)
        self.worker.finished.connect(self.on_processing_finished)
        self.worker.start()
        
    def on_processing_finished(self, success):
        """Handle processing completion."""
        self.process_btn.setEnabled(True)
        self.import_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        if success:
            self.apply_btn.setEnabled(True)
            self.log_message("Ready to apply edits to DaVinci Resolve.")
        else:
            QMessageBox.critical(self, "Processing Error", "Failed to process media. Check the log for details.")
            
    def apply_edits(self):
        """Apply the generated edit plan to DaVinci Resolve."""
        try:
            from core.edit_planner import EditPlanner
            
            self.log_message("Connecting to DaVinci Resolve...")
            
            # Note: This would need the actual edit plan data
            # For now, just show a message
            QMessageBox.information(
                self,
                "DaVinci Resolve",
                "Make sure DaVinci Resolve is running with a project and timeline open.\n\n"
                "The AI will apply the generated edit plan to your current timeline."
            )
            
            self.log_message("Edit application initiated.")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to connect to Resolve: {str(e)}")
            self.log_message(f"Error: {str(e)}")
