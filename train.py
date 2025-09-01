import mnist_loader
import network

# Cargar datos
training_data, validation_data, test_data = mnist_loader.load_data_wrapper()

# Crear la red
net = network.Network([784, 30, 10])  # 784 entradas, 30 neuronas ocultas, 10 salidas

# Entrenar
net.SGD(training_data, epochs=30, mini_batch_size=10, eta=3.0, test_data=test_data)
