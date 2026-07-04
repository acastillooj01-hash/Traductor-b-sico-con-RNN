import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense

tf.random.set_seed(42)
np.random.seed(42)

print("TensorFlow:", tf.__version__)

translation_pairs = [
 ('привет', 'hola'),
 ('здравствуй', 'hola'),
 ('доброе утро', 'buenos días'),
 ('добрый день', 'buenas tardes'),
 ('добрый вечер', 'buenas noches'),
 ('спокойной ночи', 'buenas noches'),
 ('спасибо', 'gracias'),
 ('большое спасибо', 'muchas gracias'),
 ('пожалуйста', 'por favor'),
 ('извини', 'lo siento'),
 ('как дела', 'cómo estás'),
 ('я хорошо', 'estoy bien'),
 ('я плохо', 'estoy mal'),
 ('я устал', 'estoy cansado'),
 ('я голоден', 'tengo hambre'),
 ('я хочу воды', 'quiero agua'),
 ('я хочу есть', 'quiero comer'),
 ('где туалет', 'dónde está el baño'),
 ('сколько стоит', 'cuánto cuesta'),
 ('это дорого', 'esto es caro'),
 ('это дешево', 'esto es barato'),
 ('я студент', 'soy estudiante'),
 ('я преподаватель', 'soy profesor'),
 ('я из перу', 'soy de perú'),
 ('ты говоришь по испански', 'hablas español'),
 ('я говорю по русски', 'hablo ruso'),
 ('я не понимаю', 'no entiendo'),
 ('повтори пожалуйста', 'repite por favor'),
 ('я тебя люблю', 'te quiero'),
 ('я скучаю по тебе', 'te extraño'),
 ('до свидания', 'adiós'),
 ('увидимся завтра', 'nos vemos mañana'),
 ('сегодня холодно', 'hoy hace frío'),
 ('сегодня жарко', 'hoy hace calor'),
 ('мне нравится музыка', 'me gusta la música'),
 ('мне нравится кофе', 'me gusta el café'),
 ('я люблю читать', 'me gusta leer'),
 ('я люблю путешествовать', 'me gusta viajar'),
 ('это мой друг', 'este es mi amigo'),
 ('это моя подруга', 'esta es mi amiga'),
 ('у меня есть вопрос', 'tengo una pregunta'),
 ('помоги мне', 'ayúdame'),
 ('открой дверь', 'abre la puerta'),
 ('закрой дверь', 'cierra la puerta'),
 ('я дома', 'estoy en casa'),
 ('я в университете', 'estoy en la universidad'),
 ('я работаю', 'estoy trabajando'),
 ('я учусь', 'estoy estudiando'),
 ('мне нужно идти', 'tengo que irme'),
 ('до завтра', 'hasta mañana'),
 # nuevas 20 frases
 ('добрый друг', 'buen amigo'),
('добрая ночь', 'buena noche'),
('я счастлив', 'estoy feliz'),
('я грустный', 'estoy triste'),
('я люблю музыку', 'amo la música'),
('я люблю кофе', 'amo el café'),
('я люблю чай', 'amo el té'),
('ты мой друг', 'eres mi amigo'),
('добро пожаловать', 'bienvenido'),
('приятно познакомиться', 'mucho gusto'),
('где автобус', 'dónde está el autobús'),
('где школа', 'dónde está la escuela'),
('мне нужна помощь', 'necesito ayuda'),
('у меня нет денег', 'no tengo dinero'),
('я устала', 'estoy cansada'),
('я хочу спать', 'quiero dormir'),
('как тебя зовут', 'cómo te llamas'),
('меня зовут анна', 'me llamo Ana'),
('до скорой встречи', 'hasta pronto'),
('увидимся позже', 'nos vemos luego'),
]

df = pd.DataFrame(translation_pairs, columns=['ruso', 'espanol'])
df.head(10)

df['target_input'] = '<start> ' + df['espanol']
df['target_output'] = df['espanol'] + ' <end>'

print(df.head())

input_tokenizer = Tokenizer(filters='')
input_tokenizer.fit_on_texts(df['ruso'])

target_tokenizer = Tokenizer(filters='')
target_tokenizer.fit_on_texts(
    pd.concat([df['target_input'], df['target_output']])
)

input_sequences = input_tokenizer.texts_to_sequences(df['ruso'])
target_input_sequences = target_tokenizer.texts_to_sequences(df['target_input'])
target_output_sequences = target_tokenizer.texts_to_sequences(df['target_output'])

print('Ejemplo ruso tokenizado:', input_sequences[0])
print('Ejemplo español entrada tokenizado:', target_input_sequences[0])
print('Ejemplo español salida tokenizado:', target_output_sequences[0])

max_encoder_seq_length = max(len(seq) for seq in input_sequences)
max_decoder_seq_length = max(len(seq) for seq in target_input_sequences)

encoder_input_data = pad_sequences(
    input_sequences,
    maxlen=max_encoder_seq_length,
    padding='post'
)

decoder_input_data = pad_sequences(
    target_input_sequences,
    maxlen=max_decoder_seq_length,
    padding='post'
)

decoder_target_data = pad_sequences(
    target_output_sequences,
    maxlen=max_decoder_seq_length,
    padding='post'
)

num_encoder_tokens = len(input_tokenizer.word_index) + 1
num_decoder_tokens = len(target_tokenizer.word_index) + 1

print('Longitud encoder:', max_encoder_seq_length)
print('Longitud decoder:', max_decoder_seq_length)
print('Vocab ruso:', num_encoder_tokens)
print('Vocab español:', num_decoder_tokens)

decoder_target_data = np.expand_dims(decoder_target_data, -1)
print('Shape target:', decoder_target_data.shape)

# ============================================================
# Construcción del modelo Encoder–Decoder con LSTM
# ============================================================

embedding_dim = 64
latent_dim = 128

# ---------------- Encoder ----------------
encoder_inputs = Input(shape=(None,), name='encoder_inputs')

encoder_embedding = Embedding(
    input_dim=num_encoder_tokens,
    output_dim=embedding_dim,
    mask_zero=True,
    name='encoder_embedding'
)(encoder_inputs)

encoder_lstm = LSTM(
    latent_dim,
    return_state=True,
    name='encoder_lstm'
)

_, state_h, state_c = encoder_lstm(encoder_embedding)

encoder_states = [state_h, state_c]

# ---------------- Decoder ----------------
decoder_inputs = Input(shape=(None,), name='decoder_inputs')

decoder_embedding_layer = Embedding(
    input_dim=num_decoder_tokens,
    output_dim=embedding_dim,
    mask_zero=True,
    name='decoder_embedding'
)

decoder_embedding = decoder_embedding_layer(decoder_inputs)

decoder_lstm = LSTM(
    latent_dim,
    return_sequences=True,
    return_state=True,
    name='decoder_lstm'
)

decoder_outputs, _, _ = decoder_lstm(
    decoder_embedding,
    initial_state=encoder_states
)

decoder_dense = Dense(
    num_decoder_tokens,
    activation='softmax',
    name='decoder_dense'
)

decoder_outputs = decoder_dense(decoder_outputs)

model = Model(
    [encoder_inputs, decoder_inputs],
    decoder_outputs
)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# Entrenamiento
# ============================================================

history = model.fit(
    [encoder_input_data, decoder_input_data],
    decoder_target_data,
    batch_size=8,
    epochs=300,
    validation_split=0.2,
    verbose=1
)

print("Entrenamiento finalizado.")

# ============================================================
# Visualizar pérdida y accuracy
# ============================================================

import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel("Época")
plt.ylabel("Loss")
plt.title("Curva de pérdida")
plt.legend()
plt.show()

plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Época")
plt.ylabel("Accuracy")
plt.title("Curva de Accuracy")
plt.legend()
plt.show()


# ============================================================
# Modelos de inferencia
# ============================================================

encoder_model = Model(encoder_inputs, encoder_states)

decoder_state_input_h = Input(shape=(latent_dim,), name='decoder_state_input_h')
decoder_state_input_c = Input(shape=(latent_dim,), name='decoder_state_input_c')

decoder_states_inputs = [
    decoder_state_input_h,
    decoder_state_input_c
]

decoder_inputs_single = Input(shape=(1,), name='decoder_input_single')

decoder_embedding_single = decoder_embedding_layer(decoder_inputs_single)

decoder_outputs_single, state_h_single, state_c_single = decoder_lstm(
    decoder_embedding_single,
    initial_state=decoder_states_inputs
)

decoder_states_single = [
    state_h_single,
    state_c_single
]

decoder_outputs_single = decoder_dense(decoder_outputs_single)

decoder_model = Model(
    [decoder_inputs_single] + decoder_states_inputs,
    [decoder_outputs_single] + decoder_states_single
)


# ============================================================
# Función para traducir
# ============================================================

reverse_target_word_index = {
    index: word
    for word, index in target_tokenizer.word_index.items()
}

start_token = target_tokenizer.word_index['<start>']
end_token = target_tokenizer.word_index['<end>']


def translate(sentence):

    sequence = input_tokenizer.texts_to_sequences([sentence])

    sequence = pad_sequences(
        sequence,
        maxlen=max_encoder_seq_length,
        padding='post'
    )

    states_value = encoder_model.predict(sequence, verbose=0)

    target_sequence = np.array([[start_token]])

    translated_words = []

    for _ in range(max_decoder_seq_length):

        output_tokens, h, c = decoder_model.predict(
            [target_sequence] + states_value,
            verbose=0
        )

        sampled_token_index = np.argmax(output_tokens[0, -1, :])

        if sampled_token_index == end_token:
            break

        sampled_word = reverse_target_word_index.get(
            sampled_token_index,
            ''
        )

        if sampled_word:
            translated_words.append(sampled_word)

        target_sequence = np.array([[sampled_token_index]])

        states_value = [h, c]

    return " ".join(translated_words)


# ============================================================
# Pruebas del PDF
# ============================================================

print("\n===== PRUEBAS =====\n")

test_sentences = [
    'привет',
    'спасибо',
    'я тебя люблю',
    'доброе утро',
    'я студент',
    'я не понимаю'
]

for sentence in test_sentences:
    print(f"{sentence} -> {translate(sentence)}")


print("\n===== FRASES NUEVAS =====\n")

new_sentences = [
    'я люблю музыку',
    'я хочу спать',
    'я люблю чай'
]

for sentence in new_sentences:
    print(f"{sentence} -> {translate(sentence)}")


# ============================================================
# Guardar modelo
# ============================================================

model.save("russian_spanish_seq2seq_lstm.keras")

print("\nModelo guardado correctamente.")