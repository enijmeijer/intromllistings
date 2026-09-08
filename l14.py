# Small Language Model / Klein taalmodel
#
# ============================================
# NL: Volgende-woord voorspelling met een feedforward netwerk (mini-taalmodel)
# ============================================
# NL: Doel: gegeven een prefix als "the cat sat on" → voorspel het volgende
# NL: woord ("the"). Geen POS-tagging, geen labelen — echt voorspellen.
#
# NL: Aanpak (bewust simpel gehouden):
# NL:   - Vast venster: we kijken altijd naar de LAATSTE 3 woorden en raden
# NL:     het volgende. Geen recurrentie, geen verborgen toestand, geen
# NL:     gates — gewoon een gewoon feedforward netwerk.
# NL:   - Vanaf het eerste woord in elke zin maken we een trainingsvoorbeeld:
# NL:       "_ _ the"           → "cat"
# NL:       "_ the cat"         → "sat"
# NL:       "the cat sat"       → "on"
# NL:       "cat sat on"        → "the"
# NL:       "sat on the"        → "mat"
# NL:     (_ = padding wanneer er minder dan 3 woorden vooraf staan.)
# NL:     Eén zin van 6 woorden levert dus 5 trainingsparen.
# NL:   - Dit is in essentie het klassieke "Neural Probabilistic Language Model"
# NL:     van Bengio (2003), de directe voorloper van moderne taalmodellen.
# ============================================
# EN: Next-word prediction with a feedforward network (mini language model)
# ============================================
# EN: Goal: given a prefix such as "the cat sat on" → predict the next
# EN: word ("the"). No POS-tagging, no labelling — genuine prediction.
#
# EN: Approach (deliberately kept simple):
# EN:   - Fixed window: we always look at the LAST 3 words and guess
# EN:     the next one. No recurrence, no hidden state, no
# EN:     gates — just a plain feedforward network.
# EN:   - Starting from the first word in each sentence we create a training example:
# EN:       "_ _ the"           → "cat"
# EN:       "_ the cat"         → "sat"
# EN:       "the cat sat"       → "on"
# EN:       "cat sat on"        → "the"
# EN:       "sat on the"        → "mat"
# EN:     (_ = padding when there are fewer than 3 preceding words.)
# EN:     One sentence of 6 words therefore yields 5 training pairs.
# EN:   - This is essentially the classic "Neural Probabilistic Language Model"
# EN:     by Bengio (2003), the direct predecessor of modern language models.
# ============================================

# ----------------------------
# 1. Bibliotheken / Libraries
# ----------------------------
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.layers import Embedding, Flatten, Dense, Input
from tensorflow.keras.utils import to_categorical
import numpy as np


# ----------------------------
# 2. Data: eenvoudige zinnen met structurele herhaling / Data: simple sentences with structural repetition
# ----------------------------
# NL: Bewust een kleine "speelgoed-taal" met veel herhaling. Het model heeft
# NL: weinig data, dus we maken het leren makkelijk door dezelfde structuur
# NL: meerdere keren te gebruiken met andere woorden ("the cat sat on the
# NL: mat" / "the dog sat on the rug" / ...).
# EN: Deliberately a small "toy language" with lots of repetition. The
# EN: model has little data, so we make learning easier by reusing the
# EN: same structure multiple times with different words ("the cat sat
# EN: on the mat" / "the dog sat on the rug" / ...).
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
# 3. Tokenisatie / Tokenization
# ----------------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts(train_sentences)
vocab_size = len(tokenizer.word_index) + 1   # +1 voor padding-index 0 / +1 for padding index 0
sequences = tokenizer.texts_to_sequences(train_sentences)
print("Sequences: ", sequences)

print(f"Aantal unieke woorden: {vocab_size - 1}")
print(f"Woordenboek: {tokenizer.word_index}")


# ----------------------------
# 4. Trainingsparen genereren (laatste 3 woorden → volgend woord) / Generate training pairs (last 3 words → next word)
# ----------------------------
# WINDOW = hoeveel voorgaande woorden het model mag zien. Klein = simpel. / WINDOW = how many preceding words the model is allowed to see. Small = simple.
WINDOW = 3

# NL: Voor elke zin, voor elke positie i ≥ 1:
# NL:   input  = de laatste WINDOW woorden vóór positie i (links gepad met 0)
# NL:   label  = het i-de woord (= het "volgende" woord)
# EN: For every sentence, for every position i ≥ 1:
# EN:   input  = the last WINDOW words before position i (left-padded with 0)
# EN:   label  = the i-th word (= the "next" word)
input_sequences = []
next_word_labels = []
for seq in sequences:
    for i in range(1, len(seq)):
        prefix = seq[max(0, i - WINDOW):i]   # max. WINDOW woorden / max. WINDOW words
        input_sequences.append(prefix)
        next_word_labels.append(seq[i])

# NL: Pad links ('pre') met nullen tot lengte WINDOW. Zo heeft élk
# NL: trainingsvoorbeeld exact dezelfde vorm — handig voor een feedforward
# NL: netwerk, dat een vaste inputgrootte nodig heeft.
# EN: Pad on the left ('pre') with zeros to length WINDOW. This way every
# EN: training example has exactly the same shape — useful for a
# EN: feedforward network, which needs a fixed input size.
X = pad_sequences(input_sequences, maxlen=WINDOW, padding='pre')
y = to_categorical(next_word_labels, num_classes=vocab_size)

print(f"\nAantal trainingsparen: {len(X)}")
print(f"Venstergrootte: {WINDOW}")
print(f"Voorbeeld trainingspaar (eerste): X={X[0]}, y-index={next_word_labels[0]}")


# ----------------------------
# 5. Model: Embedding → Flatten → Dense(ReLu) → Dense(Softmax)
# ----------------------------
# NL: - Embedding: zet elk woord-id om in een vector van 16 getallen.
# NL: - Flatten: plakt de 3 woordvectoren achter elkaar tot één lange vector
# NL:   (3 × 16 = 48 getallen). Dit is de "samenvatting" van de context.
# NL: - Dense(64, relu): één verborgen laag die patronen leert.
# NL: - Dense(vocab_size, softmax): de uitvoerlaag, bepaalt voor elk woord
# NL:   een kans. De grootste kans wordt het meest waarschijnlijke volgende
# NL:   woord.
# EN: - Embedding: turns each word id into a vector of 16 numbers.
# EN: - Flatten: concatenates the 3 word vectors into one long vector
# EN:   (3 × 16 = 48 numbers). This is the "summary" of the context.
# EN: - Dense(64, relu): a single hidden layer that learns patterns.
# EN: - Dense(vocab_size, softmax): the output layer, computes a
# EN:   probability for each word. The highest probability becomes the
# EN:   most likely next word.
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
# 6. Trainen / Training
# ----------------------------
# NL: Veel epochs omdat de dataset minuscuul is — het model moet de
# NL: patronen meerdere keren zien om ze in te slijpen.
# EN: Many epochs because the dataset is tiny — the model needs to see
# EN: the patterns multiple times to internalize them.
model.fit(X, y, epochs=200, batch_size=8, verbose=0)
final_loss, final_acc = model.evaluate(X, y, verbose=0)
print(f"\nNa training — loss: {final_loss:.3f}, accuracy: {final_acc:.3f}")


# ----------------------------
# 7. Helper: voorspel het volgende woord / Helper: predict the next word
# ----------------------------
index_to_word = {i: w for w, i in tokenizer.word_index.items()}


def predict_next_word(seed_text):
    tokens = seed_text.lower().split()
    seq = tokenizer.texts_to_sequences([tokens])[0]
    # Alleen de laatste WINDOW woorden gebruiken, links gepad indien nodig. / Only use the last WINDOW words, left-padded if necessary.
    seq = seq[-WINDOW:]
    padded = pad_sequences([seq], maxlen=WINDOW, padding='pre')
    preds = model.predict(padded, verbose=0)[0]
    next_idx = int(np.argmax(preds))
    return index_to_word.get(next_idx, '<onbekend>')


# ----------------------------
# 8. Demo: voorspel één volgend woord per prefix / Demo: predict one next word per prefix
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
# 9. Bonus: hele zin genereren door iteratief te voorspellen / Bonus: generate a whole sentence by iterative prediction
# ----------------------------
# NL: Klassiek autoregressief genereren: voorspel een woord, plak het achter
# NL: de prefix, voorspel het volgende, enzovoort. Zo werkt GPT in essentie
# NL: ook — alleen met een veel groter model, een groter venster en veel
# NL: meer data.
# EN: Classic autoregressive generation: predict a word, append it to
# EN: the prefix, predict the next one, and so on. This is essentially
# EN: how GPT works too — just with a much larger model, a bigger
# EN: window, and a lot more data.
def generate_sentence(seed_text, max_words=8):
    result = seed_text
    for _ in range(max_words):
        next_word = predict_next_word(result)
        result += " " + next_word
    return result


print("\n--- Iteratieve zin-generatie ---")
for seed in ["the cat", "the dog", "she reads", "he writes"]:
    print(f"Seed: '{seed}' → '{generate_sentence(seed, max_words=5)}'")
