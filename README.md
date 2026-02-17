# Audio Chord Detection Tool

A Python-based chord detection system that analyzes audio files and identifies chord progressions using chromagram analysis and template matching.

## Features

- **Automatic chord detection** from audio files (MP3, WAV, FLAC, etc.)
- **Chromagram visualization** showing pitch class energy over time
- **Multiple chord types** supported: major, minor, diminished, augmented
- **Confidence scoring** for each detected chord
- **Customizable analysis** with adjustable segment duration
- **Clean output** with timestamps and simplified progression view

## Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup

1. Clone this repository:
```bash
git clone https://github.com/yourusername/chord-detector.git
cd chord-detector
```

2. (Optional but recommended) Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install required packages:
```bash
pip install librosa matplotlib scipy numpy
```

## Usage

### Basic Usage

1. Place your audio file in the project directory or note its path

2. Update the `audio_file` variable in the script:
```python
audio_file = "your_song.mp3"
```

3. Run the script:
```bash
python chord_detector.py
```

### Example Output

```
Detected Chord Progression:
--------------------------------------------------
Time (s)     Chord      Confidence  
--------------------------------------------------
0.00         C          0.856       
2.00         Am         0.782       
4.00         F          0.823       
6.00         G          0.791       

Simplified progression:
C - Am - F - G
```

### Customizing Analysis

You can adjust the segment duration for more granular or broader analysis:

```python
# Analyze in 1-second segments for more detail
chords = detector.detect_chords(segment_duration=1.0)

# Analyze in 4-second segments for broader view
chords = detector.detect_chords(segment_duration=4.0)
```

## How It Works

1. **Audio Loading**: Loads audio file and converts to mono using librosa
2. **Chromagram Extraction**: Uses Constant-Q Transform (CQT) to extract pitch class energy across time
3. **Template Matching**: Compares each time segment against chord templates (major, minor, dim, aug)
4. **Chord Selection**: Selects best-matching chord for each segment based on correlation score
5. **Visualization**: Displays chromagram showing pitch activity over time

## Technical Details

### Chord Templates

The system uses 12-dimensional pitch class vectors for matching:
- **Major**: Root, Major 3rd, Perfect 5th
- **Minor**: Root, Minor 3rd, Perfect 5th
- **Diminished**: Root, Minor 3rd, Diminished 5th
- **Augmented**: Root, Major 3rd, Augmented 5th

### Parameters

- `hop_length`: Number of samples between analysis frames (default: 512)
- `segment_duration`: Duration in seconds for each chord analysis (default: 2.0)

## Limitations

- Works best with clean, monophonic or simple polyphonic recordings
- May struggle with complex jazz voicings or dense textures
- Currently detects only basic triad types (no 7ths, extended chords)
- Requires relatively stable chord changes (brief passing chords may be missed)

## Future Improvements

- [ ] Add 7th chord detection (maj7, min7, dom7, min7b5)
- [ ] Implement smoothing algorithm to filter brief misdetections
- [ ] Add real-time detection with PyAudio
- [ ] Export results to MIDI, JSON, or CSV
- [ ] Machine learning model for improved accuracy
- [ ] GUI interface with waveform display
- [ ] Batch processing for multiple files
- [ ] Key detection and roman numeral analysis

## Dependencies

- **librosa** (0.10.0+): Audio analysis and feature extraction
- **numpy** (1.20.0+): Numerical computing
- **scipy** (1.7.0+): Scientific computing and signal processing
- **matplotlib** (3.3.0+): Visualization

## Contributing

Contributions are welcome! Feel free to submit issues or pull requests.

## License

MIT License - feel free to use this project for learning or commercial purposes.

## Author

Valentina - [GitHub](https://github.com/yourusername)

## Acknowledgments

- Built using the librosa library for audio analysis
- Inspired by music information retrieval research in automatic chord recognition
