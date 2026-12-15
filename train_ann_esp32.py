from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    accuracy_score,
)

# ==================================================
# 1. CONFIGURATION
# ==================================================
BASE = Path(__file__).resolve().parent
OUT = BASE / 'ESP32_HVAC'
OUT.mkdir(exist_ok=True)

SEED = 40
EPOCHS = 300
BATCH_SIZE = 1

ROOMS = ['Living_Room', 'Bedroom', 'Kitchen', 'Bathroom']
NUM = ['Temp_C', 'Humidity_Pct', 'Occupancy']
LABELS = ['OFF', 'HEATING', 'COOLING']
CLASS_IDS = [0, 1, 2]

NUM_INPUTS = 7
NUM_OUTPUTS = 3

tf.keras.utils.set_random_seed(SEED)

# ==================================================
# 2. LOAD DATASET
# ==================================================
data = pd.read_csv(BASE / 'smart_home_iot_for_esp32.csv')

assert not data[NUM + ['Room', 'HVAC_Status']].isna().any().any()
assert set(data.Room) <= set(ROOMS)
assert set(data.HVAC_Status) == set(LABELS)

print('\nDataset shape:', data.shape)
print('\nClass distribution:')
print(data['HVAC_Status'].value_counts())

X = data[NUM + ['Room']]
y = data.HVAC_Status.map({
    'OFF': 0,
    'HEATING': 1,
    'COOLING': 2,
}).astype(np.int32)

# ==================================================
# 3. SPLIT DATASET
# Training   : 70%
# Validation : 15%
# Testing    : 15%
# ==================================================
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=SEED,
    stratify=y,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.15 / 0.85,
    random_state=SEED,
    stratify=y_dev,
)

# ==================================================
# 4. DATA PREPROCESSING
# ==================================================
scaler = StandardScaler().fit(X_train[NUM])


def preprocess(frame):
    # Standardization
    numeric = scaler.transform(frame[NUM])

    # One-hot encoding
    room = np.column_stack([
        (frame.Room == r).to_numpy()
        for r in ROOMS
    ])

    return np.concatenate([numeric, room], axis=1).astype(np.float32)


Xtr, Xva, Xte = map(preprocess, [X_train, X_val, X_test])

print('\nTrain/Val/Test:', len(Xtr), len(Xva), len(Xte))
print('\nInput shape:', Xtr.shape)

# ==================================================
# 5. ANN ARCHITECTURE
# 7 Input - 8 Hidden - 3 Output
# ==================================================
model = tf.keras.Sequential([
    tf.keras.Input(shape=(NUM_INPUTS,)),
    tf.keras.layers.Dense(8, activation='sigmoid'),
    tf.keras.layers.Dense(NUM_OUTPUTS, activation='softmax'),
])

model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
)

model.summary()

# ==================================================
# 6. CALLBACK: BEST VALIDATION MACRO F1
# ==================================================
class BestMacroF1(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best = (-1.0, -float('inf'))
        self.scores = []
        self.weights = None
        self.epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        # Three output probabilities
        p = self.model(Xva, training=False).numpy()

        # Multiclass prediction
        pred = np.argmax(p, axis=1)
        score = f1_score(
            y_val,
            pred,
            average='macro',
            labels=CLASS_IDS,
            zero_division=0,
        )
        self.scores.append(score)

        key = (score, -logs['val_loss'])
        if key > self.best:
            self.best = key
            self.weights = self.model.get_weights()
            self.epoch = epoch + 1

        print(f'Validation Macro-F1: {score:.4f}')


best = BestMacroF1()

# ==================================================
# 7. MODEL TRAINING
# ==================================================
history = model.fit(
    Xtr,
    y_train,
    validation_data=(Xva, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=[best],
    verbose=2,
)

# Restore best model weights
model.set_weights(best.weights)

print('\nBest epoch:', best.epoch)
print('Best validation Macro-F1:', best.best[0])

# ==================================================
# 8. MODEL EVALUATION
# ==================================================
test_loss, test_accuracy = model.evaluate(Xte, y_test, verbose=0)

# Output shape: (number of samples, 3)
p = model(Xte, training=False).numpy()

# Select the highest probability
pred = np.argmax(p, axis=1)

test_f1 = f1_score(
    y_test,
    pred,
    labels=CLASS_IDS,
    average='macro',
    zero_division=0,
)

print('\n========== TEST RESULTS ==========')
print(f'Test Loss     : {test_loss:.4f}')
print(f'Test Accuracy : {test_accuracy * 100:.2f}%')
print(f'Macro F1-score: {test_f1 * 100:.2f}%')

if test_accuracy >= 0.85:
    print('Accuracy target 85%: ACHIEVED')
else:
    print('Accuracy target 85%: NOT ACHIEVED')

report = classification_report(
    y_test,
    pred,
    labels=CLASS_IDS,
    target_names=LABELS,
    zero_division=0,
)

print('\nClassification Report:\n')
print(report)

(BASE / 'classification_report.txt').write_text(
    f'Best epoch: {best.epoch}\n'
    f'Test accuracy: {test_accuracy:.6f}\n'
    f'Macro F1-score: {test_f1:.6f}\n\n'
    + report,
    encoding='utf-8',
)

# ==================================================
# 9. CONFUSION MATRIX
# ==================================================
cm = confusion_matrix(y_test, pred, labels=CLASS_IDS)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=LABELS,
)
disp.plot(cmap='Blues', values_format='d')

plt.title('ANN HVAC Confusion Matrix')
plt.tight_layout()
plt.savefig(BASE / 'confusion_matrix.png', dpi=300)
plt.close()

# ==================================================
# 10. TRAINING HISTORY
# ==================================================
h = pd.DataFrame(history.history)
h['val_macro_f1'] = best.scores
h.index += 1
h.to_csv(BASE / 'history.csv', index_label='epoch')

# Loss graph
h[['loss', 'val_loss']].plot(
    xlabel='Epoch',
    ylabel='Loss',
    title='Training and Validation Loss',
    grid=True,
)
plt.axvline(best.epoch, linestyle='--', color='gray', label='Best Epoch')
plt.legend()
plt.tight_layout()
plt.savefig(BASE / 'loss.png', dpi=300)
plt.close()

# Accuracy graph
h[['accuracy', 'val_accuracy']].plot(
    xlabel='Epoch',
    ylabel='Accuracy',
    title='Training and Validation Accuracy',
    grid=True,
)
plt.axhline(0.85, linestyle='--', color='red', label='Target Accuracy 85%')
plt.axvline(best.epoch, linestyle='--', color='gray', label='Best Epoch')
plt.legend()
plt.tight_layout()
plt.savefig(BASE / 'accuracy.png', dpi=300)
plt.close()

# Macro F1 graph
h[['val_macro_f1']].plot(
    xlabel='Epoch',
    ylabel='Macro F1-score',
    title='Validation Macro F1-score',
    grid=True,
)
plt.tight_layout()
plt.savefig(BASE / 'macro_f1.png', dpi=300)
plt.close()

# ==================================================
# 11. CONVERT MODEL TO TENSORFLOW LITE
# ==================================================
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
content = converter.convert()

# ==================================================
# 12. VERIFY TFLITE MODEL
# ==================================================
interpreter = tf.lite.Interpreter(
    model_content=content,
    experimental_op_resolver_type=(
        tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    ),
)
interpreter.allocate_tensors()

ops = {op['op_name'] for op in interpreter._get_ops_details()}
print('\nTFLite operators:', sorted(ops))

# Operators supported by ESP32 resolver
supported_ops = {'FULLY_CONNECTED', 'LOGISTIC', 'SOFTMAX'}
unsupported_ops = ops - supported_ops
if unsupported_ops:
    raise ValueError(
        f'Operators missing from ESP32 resolver: {sorted(unsupported_ops)}'
    )

inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

# Verify Float32 input and output
assert inp['dtype'] == np.float32
assert out['dtype'] == np.float32

# Verify input and output dimensions
assert tuple(inp['shape']) == (1, NUM_INPUTS)
assert tuple(out['shape']) == (1, NUM_OUTPUTS)

print('TFLite input shape :', inp['shape'])
print('TFLite output shape:', out['shape'])

# ==================================================
# 13. TFLITE INFERENCE TEST
# ==================================================
q = []
for row in Xte:
    interpreter.set_tensor(inp['index'], row.reshape(1, NUM_INPUTS))
    interpreter.invoke()
    probabilities = interpreter.get_tensor(out['index'])[0].copy()
    q.append(probabilities)

q = np.asarray(q, dtype=np.float32)

# Verify numerical parity between Keras and TFLite
np.testing.assert_allclose(q, p, atol=1e-5, rtol=1e-5)

# Verify Softmax output
np.testing.assert_allclose(q.sum(axis=1), np.ones(len(q)), atol=1e-5)

# Multiclass TFLite prediction
pred_tflite = np.argmax(q, axis=1)
tflite_accuracy = accuracy_score(y_test, pred_tflite)
tflite_f1 = f1_score(
    y_test,
    pred_tflite,
    average='macro',
    labels=CLASS_IDS,
    zero_division=0,
)

print('\n========== TFLITE RESULTS ==========')
print('TFLite size:', len(content), 'bytes')
print(f'TFLite accuracy: {tflite_accuracy * 100:.2f}%')
print(f'TFLite Macro F1: {tflite_f1 * 100:.2f}%')
print(
    '\nTFLite classification report:\n',
    classification_report(
        y_test,
        pred_tflite,
        labels=CLASS_IDS,
        target_names=LABELS,
        zero_division=0,
    ),
)

# ==================================================
# 14. SAVE KERAS AND TFLITE MODEL
# ==================================================
model.save(BASE / 'ann_hvac.keras')
(BASE / 'ann_hvac.tflite').write_bytes(content)

# ==================================================
# 15. GENERATE MODEL.H FOR ESP32
# ==================================================
lines = [
    ', '.join(f'0x{b:02x}' for b in content[i:i + 12])
    for i in range(0, len(content), 12)
]

(OUT / 'model.h').write_text(
    '#pragma once\n\n'
    'alignas(16) const unsigned char hvac_model[] = {\n  '
    + ',\n  '.join(lines)
    + '\n};\n\n'
    + f'const unsigned int hvac_model_len = {len(content)};\n',
    encoding='utf-8',
)

# ==================================================
# 16. GENERATE PREPROCESSING.H FOR ESP32
# ==================================================
def floats(a):
    return ', '.join(f'{float(v):.9e}f' for v in a)


(OUT / 'preprocessing.h').write_text(
    '#pragma once\n\n'
    'const float MEAN[3] = {' + floats(scaler.mean_) + '};\n'
    'const float SCALE[3] = {' + floats(scaler.scale_) + '};\n\n'
    'const char* const HVAC_LABELS[3] = {\n'
    '  "OFF",\n'
    '  "HEATING",\n'
    '  "COOLING"\n'
    '};\n',
    encoding='utf-8',
)

# ==================================================
# 17. EXAMPLE PREDICTION
# ==================================================
print('\n========== EXAMPLE PREDICTION ==========')
print('Raw test input:', X_test.iloc[0].to_dict())
print('Preprocessed input:', Xte[0])
print('Actual class:', LABELS[int(y_test.iloc[0])])

print('\nTFLite output probabilities:')
for label, probability in zip(LABELS, q[0]):
    print(f'{label}: {probability:.6f} ({probability * 100:.2f}%)')

print('\nPredicted HVAC status:', LABELS[pred_tflite[0]])
print('\nHeaders saved in:', OUT)
print('\nTraining and conversion completed.')