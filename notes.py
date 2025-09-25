import os
import pretty_midi
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout


def midi_to_notes(midi_file):
    try:
        pm = pretty_midi.PrettyMIDI(midi_file)
        notes = []
        if pm.instruments:  # check if file has at least one instrument
            for note in pm.instruments[0].notes:   # first instrument only
                notes.append(note.pitch)  # only pitch
        return notes
    except Exception as e:
        print(f"Skipping {midi_file} due to error: {e}")
        return []


filepath = "./archive"

# Collect all MIDI file paths
midi_files = []
for root, dirs, files in os.walk(filepath):
    for file in files:
        if file.endswith(".mid"):
            midi_files.append(os.path.join(root, file))

all_notes = []

# Use ThreadPoolExecutor for parallel MIDI parsing
with ThreadPoolExecutor(max_workers=8) as executor:  # adjust workers based on CPU
    futures = {executor.submit(midi_to_notes, f): f for f in midi_files}
    for future in as_completed(futures):
        notes = future.result()
        all_notes.append(notes)

# Create mappings

note_to_int = {note: i for i, note in enumerate(range(128))}  # MIDI notes range from 0 to 127
int_to_note = {i: note for note, i in note_to_int.items()}

print(f"Collected {len(all_notes)} notes.")
print(f"First 10 notes: {all_notes[:10]}")


# padding and masing so that all sequences are of the same length

max_length = max(len(notes) for notes in all_notes)

def padded(all_notes, max_length):
    padded_notes = []
    for notes in all_notes:
        padded = notes + [0] * (max_length - len(notes))  # pad with zeros
        padded_notes.append(padded)
    return padded_notes

padded_notes = padded(all_notes, max_length)

# Convert to numpy arrays
padded_notes = np.array(padded_notes)

sequence_length = 50
X_train = []
y_train = []

for notes in all_notes:
    for i in range(len(notes) - sequence_length):
        seq_in = notes[i:i + sequence_length]
        seq_out = notes[i + sequence_length]
        X_train.append(seq_in)
        y_train.append(seq_out)

X_train = np.array(X_train)
y_train = np.array(y_train)
vocab_size = len(note_to_int)

model = Sequential([
    Embedding(input_dim=vocab_size+1, output_dim=100, mask_zero=True), # +1 for padding index 0 ignoring 0 padded values
    LSTM(256, return_sequences=True),
    Dropout(0.3),
    LSTM(256),
    Dense(vocab_size, activation='softmax')
])

if __name__ == "__main__":
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=1, batch_size=164)
    model.save('midi_note_model2.h5')

