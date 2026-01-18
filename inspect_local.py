# inspect_local.py
import sys, traceback
print("Python:", sys.executable)
try:
    import tensorflow as tf, google.protobuf as pb
    print("tensorflow:", tf.__version__)
    print("protobuf:", pb.__version__)
except Exception as e:
    print("Import error:", repr(e))
    traceback.print_exc()

print("\nTrying to load model mymodel_final.h5 ...")
try:
    import tensorflow as tf
    m = tf.keras.models.load_model("mymodel_final.h5", compile=False)
    print("Loaded model OK, input_shape:", getattr(m, "input_shape", None))
    try:
        print("model.summary():")
        m.summary()
    except Exception as e:
        print("Could not print summary:", e)
except Exception:
    print("Model load failed — traceback follows:")
    traceback.print_exc()
