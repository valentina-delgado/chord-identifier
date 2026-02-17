import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

class ChordDetector:
    def __init__(self, audio_file):
        """
        Initialize chord detector with an audio file.
        
        Args:
            audio_file: Path to audio file (mp3, wav, etc.)
        """
        self.audio_file = audio_file
        self.y, self.sr = librosa.load(audio_file)
        
        # Pitch class names
        self.pitch_classes = ['C', 'C#', 'D', 'D#', 'E', 'F', 
                             'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        # Chord templates (major, minor, diminished, augmented)
        self.chord_templates = {
            'maj': [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],  # root, maj3, P5
            'min': [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],  # root, min3, P5
            'dim': [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],  # root, min3, dim5
            'aug': [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # root, maj3, aug5
        }
    
    def extract_chromagram(self, hop_length=512):
        """
        Extract chromagram from audio using constant-Q transform.
        
        Args:
            hop_length: Number of samples between frames
            
        Returns:
            Chromagram matrix and time axis
        """
        # Use CQT-based chromagram for better pitch resolution
        chroma = librosa.feature.chroma_cqt(y=self.y, sr=self.sr, 
                                            hop_length=hop_length)
        
        # Get time axis
        times = librosa.frames_to_time(np.arange(chroma.shape[1]), 
                                       sr=self.sr, hop_length=hop_length)
        
        return chroma, times
    
    def match_chord(self, chroma_frame):
        """
        Match a single chroma frame to the best chord template.
        
        Args:
            chroma_frame: 12-element array of pitch class strengths
            
        Returns:
            Tuple of (chord_name, confidence_score)
        """
        # Normalize the chroma frame
        chroma_norm = chroma_frame / (np.sum(chroma_frame) + 1e-10)
        
        best_match = None
        best_score = -1
        
        # Try all root notes and chord types
        for root in range(12):
            for chord_type, template in self.chord_templates.items():
                # Rotate template to match root note
                rotated_template = np.roll(template, root)
                
                # Calculate correlation score
                score = np.dot(chroma_norm, rotated_template)
                
                if score > best_score:
                    best_score = score
                    chord_name = self.pitch_classes[root]
                    
                    # Add chord quality suffix
                    if chord_type == 'maj':
                        best_match = chord_name
                    elif chord_type == 'min':
                        best_match = chord_name + 'm'
                    elif chord_type == 'dim':
                        best_match = chord_name + 'dim'
                    elif chord_type == 'aug':
                        best_match = chord_name + 'aug'
        
        return best_match, best_score
    
    def detect_chords(self, segment_duration=2.0, hop_length=512):
        """
        Detect chords throughout the audio file.
        
        Args:
            segment_duration: Duration in seconds to analyze per chord
            hop_length: Hop length for chromagram
            
        Returns:
            List of tuples (time, chord_name, confidence)
        """
        chroma, times = self.extract_chromagram(hop_length=hop_length)
        
        # Calculate frames per segment
        frames_per_segment = int(segment_duration * self.sr / hop_length)
        
        chords = []
        
        # Process in segments
        for i in range(0, chroma.shape[1], frames_per_segment):
            # Average chroma over segment
            segment = chroma[:, i:i+frames_per_segment]
            avg_chroma = np.mean(segment, axis=1)
            
            # Match to chord
            chord, confidence = self.match_chord(avg_chroma)
            
            # Get time position
            time_pos = times[i]
            
            chords.append((time_pos, chord, confidence))
        
        return chords
    
    def visualize_chromagram(self, hop_length=512):
        """
        Visualize the chromagram of the audio file.
        """
        chroma, times = self.extract_chromagram(hop_length=hop_length)
        
        plt.figure(figsize=(12, 6))
        librosa.display.specshow(chroma, y_axis='chroma', x_axis='time', 
                                sr=self.sr, hop_length=hop_length)
        plt.colorbar()
        plt.title('Chromagram')
        plt.tight_layout()
        plt.show()
    
    def print_chord_progression(self, chords):
        """
        Print the detected chord progression in a readable format.
        
        Args:
            chords: List of (time, chord_name, confidence) tuples
        """
        print("\nDetected Chord Progression:")
        print("-" * 50)
        print(f"{'Time (s)':<12} {'Chord':<10} {'Confidence':<12}")
        print("-" * 50)
        
        for time, chord, confidence in chords:
            print(f"{time:<12.2f} {chord:<10} {confidence:<12.3f}")
        
        # Print simplified progression
        print("\nSimplified progression:")
        chord_sequence = " - ".join([chord for _, chord, _ in chords])
        print(chord_sequence)


# Example usage
if __name__ == "__main__":
    # Replace with your audio file path
    audio_file = "your_song.mp3"
    
    try:
        detector = ChordDetector(audio_file)
        
        # Detect chords with 2-second segments
        chords = detector.detect_chords(segment_duration=2.0)
        
        # Print results
        detector.print_chord_progression(chords)
        
        # Visualize chromagram
        detector.visualize_chromagram()
        
    except FileNotFoundError:
        print(f"Error: Could not find audio file '{audio_file}'")
        print("Please update the audio_file variable with a valid path.")