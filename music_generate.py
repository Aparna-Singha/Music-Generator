from tensorflow.keras.models import load_model
import numpy as np
import os
import pretty_midi
from notes import max_length, padded, int_to_note
from music21 import stream, note, instrument , chord

model = load_model('midi_note_model.h5')

filepath = "archive/.38 Special/Caught Up In You.mid"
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

notes = midi_to_notes(filepath) 

def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(preds), p=preds)

generated = notes[:]  # seed sequence

for _ in range(1000):  # adjust length for ~1:30 song
    current_seq = generated[-max_length:]
    padded_seq = padded([current_seq], max_length)
    input_seq = np.expand_dims(padded_seq[0], axis=0)

    preds = model.predict(input_seq, verbose=0)[0]
    next_note = sample_with_temperature(preds, temperature=0.8)
    generated.append(next_note)

# Convert generated notes back to MIDI
output_notes = []
for n in generated:
    if n == 0:  # skip padding
        continue
    try:
        new_note = note.Note(int_to_note[n])
    except:
        new_note = chord.Chord(int_to_note[n])  # if it's a chord
    new_note.storedInstrument = instrument.Piano()
    output_notes.append(new_note)

# Build stream and save MIDI file
midi_stream = stream.Stream(output_notes)
midi_stream.write("midi", fp="generated_music2.mid")

print("✅ Music generated and saved as generated_music.mid")
