# convert_faceqnet_to_onnx.py
import tensorflow as tf
from tensorflow import keras
import tf2onnx, onnx

keras_model = keras.models.load_model("src/FaceQnet_v1.h5", compile=False)

# Se quiser, descubra a entrada real:
# print(keras_model.inputs[0].shape)

spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input_1"),)
onnx_model, _ = tf2onnx.convert.from_keras(keras_model, input_signature=spec, opset=13)
onnx.save(onnx_model, "faceqnet_v1.onnx")
