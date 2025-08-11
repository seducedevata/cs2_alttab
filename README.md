# CS2 Audio Alt-Tab System

An audio-triggered window switching system specifically designed for Counter-Strike 2 (CS2). The system monitors audio output in real-time, detects specific game sound cues that indicate round endings or significant events, and automatically triggers an Alt+Tab action to switch to another window.

## Features

- **Real-time Audio Monitoring**: Uses Windows WASAPI for non-intrusive audio capture
- **CS2 Sound Recognition**: Detects default CS2 voice lines ("Counter-Terrorists win", "Terrorists win", etc.)
- **Custom Sound Support**: Add your own trigger sounds via file upload or live recording
- **Smart Filtering**: Prevents duplicate triggers and false positives
- **Multiple Alt-Tab Methods**: Primary SendInput method with fallback options for fullscreen compatibility
- **Global Hotkeys**: Suspend/resume monitoring and emergency stop functionality
- **Performance Optimized**: Minimal CPU/memory usage with KD-tree indexing for fast template matching
- **User-Friendly GUI**: Simple interface for configuration and real-time monitoring

## Requirements

- Windows 10/11
- Python 3.8+
- Audio output device
- Counter-Strike 2

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd cs2-audio-alttab
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install the package:
```bash
pip install -e .
```

## Usage

1. Start the application:
```bash
cs2-alttab
```

2. Configure your audio device and detection settings
3. Start monitoring
4. Launch CS2 and play normally

The system will automatically trigger Alt+Tab when it detects round-ending sounds.

## Configuration

The application stores configuration in JSON format with the following key settings:

- **Audio Device**: Select which audio device to monitor
- **Confidence Threshold**: Minimum confidence level for sound detection (0.0-1.0)
- **Throttle Delay**: Minimum time between alt-tab actions (milliseconds)
- **Custom Sounds**: Path to custom trigger sound files
- **Hotkeys**: Global hotkey combinations for suspend/resume

## Development

### Project Structure

```
src/cs2_alttab/
├── __init__.py          # Package initialization
├── models.py            # Core data models
├── logging_config.py    # Logging and error handling
└── ...                  # Additional modules (to be implemented)

tests/
├── test_models.py       # Model unit tests
├── test_logging_config.py # Logging tests
└── ...                  # Additional test modules
```

### Running Tests

```bash
python -m pytest tests/ -v
```

### Code Quality

The project follows Python best practices:
- Type hints for better code documentation
- Comprehensive error handling with custom exceptions
- Structured logging for debugging and monitoring
- Unit tests for all core functionality
- Dataclass models for clean data structures

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## Troubleshooting

### Common Issues

1. **Audio device not detected**: Ensure your audio device is set as the default output device in Windows
2. **Alt-tab not working in fullscreen**: The system will automatically try fallback methods
3. **High CPU usage**: Reduce the number of custom templates or disable feature indexing
4. **False positives**: Increase the confidence threshold in settings

### Logging

The application logs to both console and file (if configured). Log files are stored in the application directory and rotated automatically.

For debugging, set the log level to DEBUG in the configuration.