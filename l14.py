# Small Language Model
#
# ============================================
# Volgende-woord voorspelling met een feedforward netwerk (mini-taalmodel)
# ============================================
# Doel: gegeven een prefix als "the cat sat on" → voorspel het volgende
# woord ("the"). Geen POS-tagging, geen labelen — echt voorspellen.
#
# Aanpak (bewust simpel gehouden):
#   - Vast venster: we kijken altijd naar de LAATSTE 3 woorden en raden
#     het volgende. Geen recurrentie, geen verborgen toestand, geen
#     gates — gewoon een gewoon feedforward netwerk.
#   - Vanaf het eerste woord in elke zin maken we een trainingsvoorbeeld:
#       "_ _ the"           → "cat"
#       "_ the cat"         → "sat"
#       "the cat sat"       → "on"
#       "cat sat on"        → "the"
#       "sat on the"        → "mat"
#     (_ = padding wanneer er minder dan 3 woorden vooraf staan.)
#     Eén zin van 6 woorden levert dus 5 trainingsparen.
#   - Dit is in essentie het klassieke "Neural Probabilistic Language Model" 
#     van Bengio (2003), de directe voorloper van moderne taalmodellen.
# ============================================

# ----------------------------
# 1. Bibliotheken
# ----------------------------
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.layers import Embedding, Flatten, Dense, Input
from tensorflow.keras.utils import to_categorical
import numpy as np


# ----------------------------
# 2. Data: eenvoudige zinnen met structurele herhaling
# ----------------------------
# Bewust een kleine "speelgoed-taal" met veel herhaling. Het model heeft
# weinig data, dus we maken het leren makkelijk door dezelfde structuur
# meerdere keren te gebruiken met andere woorden ("the cat sat on the
# mat" / "the dog sat on the rug" / ...).
train_sentences = [
    "the cat sat on the mat",
    "the dog sat on the rug",
    "the cat sat on the chair",
    "the cat ran in the garden",
    "the dog ran in the park",
    "the cat jumped over the fence",
    "the dog jumped over the wall",
    "she reads a book in the library",
    "he reads a book in the room",
    "she writes a letter to her friend",
    "he writes a letter to his brother",
]


# ----------------------------
# 3. Tokenisatie
# ----------------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts(train_sentences)
vocab_size = len(tokenizer.word_index) + 1   # +1 voor padding-index 0
sequences = tokenizer.texts_to_sequences(train_sentences)
print("Sequences: ", sequences)

print(f"Aantal unieke woorden: {vocab_size - 1}")
print(f"Woordenboek: {tokenizer.word_index}")


# ----------------------------
# 4. Trainingsparen genereren (laatste 3 woorden → volgend woord)
# ----------------------------
# WINDOW = hoeveel voorgaande woorden het model mag zien. Klein = simpel.
WINDOW = 3

# Voor elke zin, voor elke positie i ≥ 1:
#   input  = de laatste WINDOW woorden vóór positie i (links gepad met 0)
#   label  = het i-de woord (= het "volgende" woord)
input_sequences = []
next_word_labels = []
for seq in sequences:
    for i in range(1, len(seq)):
        prefix = seq[max(0, i - WINDOW):i]   # max. WINDOW woorden
        input_sequences.append(prefix)
        next_word_labels.append(seq[i])

# Pad links ('pre') met nullen tot lengte WINDOW. Zo heeft élk
# trainingsvoorbeeld exact dezelfde vorm — handig voor een feedforward
# netwerk, dat een vaste inputgrootte nodig heeft.
X = pad_sequences(input_sequences, maxlen=WINDOW, padding='pre')
y = to_categorical(next_word_labels, num_classes=vocab_size)

print(f"\nAantal trainingsparen: {len(X)}")
print(f"Venstergrootte: {WINDOW}")
print(f"Voorbeeld trainingspaar (eerste): X={X[0]}, y-index={next_word_labels[0]}")


# ----------------------------
# 5. Model: Embedding → Flatten → Dense(ReLu) → Dense(Softmax)
# ----------------------------
# - Embedding: zet elk woord-id om in een vector van 16 getallen.
# - Flatten: plakt de 3 woordvectoren achter elkaar tot één lange vector
#   (3 × 16 = 48 getallen). Dit is de "samenvatting" van de context.
# - Dense(64, relu): één verborgen laag die patronen leert.
# - Dense(vocab_size, softmax): de uitvoerlaag, bepaalt voor elk woord 
#   een kans. De grootste kans wordt het meest waarschijnlijke volgende
#   woord.
model = Sequential([
    Input(shape=(WINDOW,)),
    Embedding(input_dim=vocab_size, output_dim=16),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(vocab_size, activation='softmax')
])
model.compile(
    optimizer=SGD(learning_rate=0.05, momentum=0.9),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()


# ----------------------------
# 6. Trainen
# ----------------------------
# Veel epochs omdat de dataset minuscuul is — het model moet de
# patronen meerdere keren zien om ze in te slijpen.
model.fit(X, y, epochs=200, batch_size=8, verbose=0)
final_loss, final_acc = model.evaluate(X, y, verbose=0)
print(f"\nNa training — loss: {final_loss:.3f}, accuracy: {final_acc:.3f}")


# ----------------------------
# 7. Helper: voorspel het volgende woord
# ----------------------------
index_to_word = {i: w for w, i in tokenizer.word_index.items()}


def predict_next_word(seed_text):
    tokens = seed_text.lower().split()
    seq = tokenizer.texts_to_sequences([tokens])[0]
    # Alleen de laatste WINDOW woorden gebruiken, links gepad indien nodig.
    seq = seq[-WINDOW:]
    padded = pad_sequences([seq], maxlen=WINDOW, padding='pre')
    preds = model.predict(padded, verbose=0)[0]
    next_idx = int(np.argmax(preds))
    return index_to_word.get(next_idx, '<onbekend>')


# ----------------------------
# 8. Demo: voorspel één volgend woord per prefix
# ----------------------------
test_prefixes = [
    "the cat",
    "the dog",
    "the cat sat on",
    "she reads a",
    "he writes a letter",
    "the cat jumped",
]

print("\n--- Voorspelling van het volgende woord ---")
for prefix in test_prefixes:
    next_word = predict_next_word(prefix)
    print(f"'{prefix}' → '{next_word}'")


# ----------------------------
# 9. Bonus: hele zin genereren door iteratief te voorspellen
# ----------------------------
# Klassiek autoregressief genereren: voorspel een woord, plak het achter
# de prefix, voorspel het volgende, enzovoort. Zo werkt GPT in essentie
# ook — alleen met een veel groter model, een groter venster en veel
# meer data.
def generate_sentence(seed_text, max_words=8):
    result = seed_text
    for _ in range(max_words):
        next_word = predict_next_word(result)
        result += " " + next_word
    return result


print("\n--- Iteratieve zin-generatie ---")
for seed in ["the cat", "the dog", "she reads", "he writes"]:
    print(f"Seed: '{seed}' → '{generate_sentence(seed, max_words=5)}'")
