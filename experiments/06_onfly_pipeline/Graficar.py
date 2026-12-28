#Graficar
from tensorflow import keras
from tensorflow.keras.utils import plot_model

model = keras.models.load_model(r"C:\Proyectos\Prueba-red\Red_llave_compartida\model_checkpoint.keras")

plot_model( model, to_file = "arquitectura.png", show_shapes = True, show_layer_names = True, expand_nested = True)