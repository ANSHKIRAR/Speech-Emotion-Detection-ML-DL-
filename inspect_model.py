# inspect_model.py
import sys, traceback, os

print("Python executable:", sys.executable)
print("CWD:", os.getcwd())

# tensorflow / keras versions
try:
    import tensorflow as tf
    print("tensorflow:", tf.__version__)
except Exception as e:
    print("tensorflow import error:", repr(e))

try:
    import keras
    print("standalone keras:", keras.__version__)
except Exception as e:
    print("standalone keras not available or import error:", repr(e))

# Attempt to load model and print input/output shapes and layer summary
MODEL_PATHS = ["mymodel_final.h5", "mymodel.h5", "mymodel_saved"]  # try common names
found = False
for p in MODEL_PATHS:
    if os.path.exists(p) or os.path.isdir(p):
        print("Found model path:", p)
        found = True
        model_path = p
        break

if not found:
    print("No model file found (looked for mymodel_final.h5, mymodel.h5, mymodel_saved).")
    sys.exit(1)

print("\nTrying to load model:", model_path)
try:
    import tensorflow as tf
    m = tf.keras.models.load_model(model_path, compile=False)
    print("Loaded model OK.")
    try:
        print("model.input_shape:", m.input_shape)
    except Exception:
        pass
    try:
        print("model.output_shape:", m.output_shape)
    except Exception:
        pass
    print("\n=== Model summary (first 50 lines) ===")
    s = []
    m.summary(print_fn=lambda x: s.append(x))
    print("\n".join(s[:50]))
except Exception:
    print("Model load failed — full traceback below:")
    traceback.print_exc()
