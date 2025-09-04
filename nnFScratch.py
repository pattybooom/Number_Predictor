import numpy as np
import sys
import matplotlib.pyplot as plt
import struct
from array import array
from os.path  import join
np.set_printoptions(threshold=sys.maxsize)

#
# MNIST Data Loader Class
#
class MnistDataloader(object):
    def __init__(self, training_images_filepath,training_labels_filepath,
                 test_images_filepath, test_labels_filepath):
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath
    
    def read_images_labels(self, images_filepath, labels_filepath):        
        labels = []
        with open(labels_filepath, 'rb') as file:
            magic, size = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
            labels = array("B", file.read())        
        
        with open(images_filepath, 'rb') as file:
            magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
            image_data = array("B", file.read())        
        images = []
        for i in range(size):
            images.append([0] * rows * cols)
        for i in range(size):
            img = np.array(image_data[i * rows * cols:(i + 1) * rows * cols])
            img = img.reshape(28, 28)
            images[i][:] = img            
        
        return images, labels
            
    def load_data(self):
        x_train, y_train = self.read_images_labels(self.training_images_filepath, self.training_labels_filepath)
        x_test, y_test = self.read_images_labels(self.test_images_filepath, self.test_labels_filepath)
        return (x_train, y_train),(x_test, y_test)        




class LayerDense:
    def __init__(self, n_inputs, n_neurons):
        # Initialize weights and biases
        self.weights = np.random.randn(n_inputs, n_neurons) * 0.1
        self.bias = np.zeros((1, n_neurons))

    # Forward pass
    def forward(self, inputs, training=True):
         # Calculate output values from inputs, weights and biases
        self.output = np.dot(inputs, self.weights) + self.bias
        if training:
            self.inputs = inputs  # only store during training

    def backward(self, dvalues):
        #parameter derivatives
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbias = np.sum(dvalues, axis=0, keepdims=True)

        #output derivatives
        self.dinputs = np.dot(dvalues, self.weights.T)

class ReLU:

    def forward(self, inputs, training=True):
        self.output = np.maximum(inputs, 0)
        if training:
            self.inputs = inputs

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()

        # Zero gradient where input values were negative
        self.dinputs[self.inputs <= 0] = 0

class SoftMax:
    def forward(self,outputs):
        exp_outputs = np.exp(outputs - np.max(outputs,axis = 1, keepdims=True))
        probabilities = exp_outputs / np.sum(exp_outputs, axis=1,keepdims=True)

        self.output = probabilities


class Loss:
    def calculate(self, output, actual):
        sample_losses = self.forward(output,actual)

        mean_sample_loss = np.mean(sample_losses)

        return mean_sample_loss
    
class CatCrossEntLoss(Loss):
    def forward(self, y_prediction, y_true):

        #finding num of samples 
        sample_num = len(y_prediction)

        #clipping data to prevent division by 0
        y_prediction_clipped = np.clip(y_prediction, 1e-7,1-1e-7)

        if len(y_true.shape) == 1:
            #for i in range(sample_num)
            #   cofidences.add(y_prediction_clipped(y_true[i])
            #///// this code iterates through each sample and extracts the correct value 

            confidences = y_prediction_clipped[range(sample_num), y_true]
        elif len(y_true.shape) == 2:
           confidences = np.sum(y_prediction_clipped * y_true, axis=1)

        loss = -np.log(confidences)
        return loss
    
class ActivationSoftMaxCrossCatEntLoss():
    def __init__(self):
        self.activation = SoftMax()
        self.loss = CatCrossEntLoss()

    def forward(self, outputs, y_true):
        self.activation.forward(outputs)

        self.output = self.activation.output
        return self.loss.calculate(self.output,y_true)
    
    def backward(self, dvalues, y_true):
        samples = len(dvalues)

        # If labels are one-hot encoded,
        # turn them into discrete values
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true, axis=1)

        # Copy so we don't modify the original variable
        self.dinputs = dvalues.copy()
        # Calculate gradient
        self.dinputs[range(samples), y_true] -= 1
        # Normalize gradient
        self.dinputs = self.dinputs / samples

class SGDOptimizer():
    def __init__(self, learning_rate=1, decay=0.0, momentum=0.):
        self.initial_learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.learning_decay = decay
        self.iterations = 1
        self.momentum = momentum
    
    def update(self, layer):
        # If we use momentum
        if self.momentum:
            # Create momentum arrays if they don't exist
            if not hasattr(layer, 'weight_momentums'):
                layer.weight_momentums = np.zeros_like(layer.weights)
                layer.bias_momentums = np.zeros_like(layer.bias)
            
            # Build weight updates with momentum - take previous updates multiplied by retain factor and update with current gradients
            weight_updates = self.momentum * layer.weight_momentums - self.current_learning_rate * layer.dweights
            layer.weight_momentums = weight_updates
            
            # Build bias updates
            bias_updates = self.momentum * layer.bias_momentums - self.current_learning_rate * layer.dbias
            layer.bias_momentums = bias_updates
        # Vanilla SGD updates (as before momentum update)
        else:
            weight_updates = -self.current_learning_rate * layer.dweights
            bias_updates = -self.current_learning_rate * layer.dbias
        
        # Update weights and biases using either vanilla or momentum updates
        layer.weights += weight_updates
        layer.bias += bias_updates

    def preUpdate(self):
        if self.learning_decay:
            self.current_learning_rate = self.initial_learning_rate * (1. / (1. + self.learning_decay * self.iterations))

    def postUpdate(self):
        self.iterations += 1

class RMSPropOptimiser():
    def __init__(self, learning_rate=0.001, decay=0.0, epsilon=1e-7, rho=0.9):
        self.initial_learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.learning_decay = decay
        self.iterations = 1
        self.epsilon = epsilon
        self.rho = rho

    def update(self, layer):
        # If layer does not contain cache arrays, create them
        if not hasattr(layer, 'weight_cache'):
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_cache = np.zeros_like(layer.bias)

        # Update cache with squared current gradients
        layer.weight_cache = self.rho * layer.weight_cache + (1 - self.rho) * layer.dweights**2
        layer.bias_cache = self.rho * layer.bias_cache + (1 - self.rho) * layer.dbias**2

        # Vanilla SGD parameter update + normalization with square rooted cache
        layer.weights += -self.current_learning_rate * layer.dweights / (np.sqrt(layer.weight_cache) + self.epsilon)
        layer.bias += -self.current_learning_rate * layer.dbias / (np.sqrt(layer.bias_cache) + self.epsilon)

    def preUpdate(self):
        if self.learning_decay:
            self.current_learning_rate = self.initial_learning_rate * (1. / (1. + self.learning_decay * self.iterations))

    def postUpdate(self):
        self.iterations += 1

class AdamOptimiser():
    def __init__(self, learning_rate=0.001, decay=0., epsilon=1e-7,beta1=0.9, beta2=0.999):
        self.initial_learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.learning_decay = decay
        self.iterations = 0
        self.epsilon = epsilon
        self.beta1 = beta1
        self.beta2 = beta2

    def update(self, layer):
        # If layer does not contain cache arrays, create them
        if not hasattr(layer, 'weight_cache'):
            layer.weight_momentums = np.zeros_like(layer.weights)
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_momentums = np.zeros_like(layer.bias)
            layer.bias_cache = np.zeros_like(layer.bias)

        # Update momentum with current gradients
        layer.weight_momentums = self.beta1 * layer.weight_momentums + (1 - self.beta1) * layer.dweights
        layer.bias_momentums = self.beta1 * layer.bias_momentums + (1 - self.beta1) * layer.dbias

        # Get corrected momentum
        # self.iterations is 0 at first pass and we need to start with 1 here
        weight_momentums_corrected = layer.weight_momentums / (1 - self.beta1 ** (self.iterations + 1))
        bias_momentums_corrected = layer.bias_momentums / (1 - self.beta1 ** (self.iterations + 1))
        # Update cache with squared current gradients
        layer.weight_cache = self.beta2 * layer.weight_cache + (1-self.beta2) * layer.dweights **2
        layer.bias_cache = self.beta2 * layer.bias_cache + (1-self.beta2) * layer.dbias **2
        # Get corrected cache
        weight_cache_corrected = layer.weight_cache / (1-self.beta2 ** (self.iterations + 1))
        bias_cache_corrected = layer.bias_cache / (1-self.beta2 ** (self.iterations + 1))

        # Vanilla SGD parameter update + normalization with square rooted cache
        layer.weights += -self.current_learning_rate * weight_momentums_corrected / (np.sqrt(weight_cache_corrected) + self.epsilon)
        layer.bias += -self.current_learning_rate * bias_momentums_corrected / (np.sqrt(bias_cache_corrected) + self.epsilon)

    def preUpdate(self):
        if self.learning_decay:
            self.current_learning_rate = self.initial_learning_rate * (1. / (1. + self.learning_decay * self.iterations))

    def postUpdate(self):
        self.iterations += 1

#//////////////////////////////////////////////////////////////////////////////////////////////////////

#
# Set file paths based on added MNIST Datasets
#
input_path = './archive'
training_images_filepath = join(input_path, 'train-images-idx3-ubyte/train-images-idx3-ubyte')
training_labels_filepath = join(input_path, 'train-labels-idx1-ubyte/train-labels-idx1-ubyte')
test_images_filepath = join(input_path, 't10k-images-idx3-ubyte/t10k-images-idx3-ubyte')
test_labels_filepath = join(input_path, 't10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte')

#
# Helper function to show a list of images with their relating titles
#
def show_images(images, title_texts):
    cols = 5
    rows = int(len(images)/cols) + 1
    plt.figure(figsize=(30,20))
    index = 1    
    for x in zip(images, title_texts):        
        image = x[0]        
        title_text = x[1]
        plt.subplot(rows, cols, index)        
        plt.imshow(image, cmap=plt.cm.gray)
        if (title_text != ''):
            plt.title(title_text, fontsize = 15);        
        index += 1
 

 
#
# Load MINST dataset
#
mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
(x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()

# print(x_train[0])
# print(str(y_train))
# show_images([x_train[0]], [y_train[0]])
# plt.show()

# Pre-process the data
# Reshape and scale the data
X_train = (np.array(x_train).reshape(len(x_train), -1) -127.5) / 255.0
X_test = (np.array(x_test).reshape(len(x_test), -1) -127.5) / 255.0
y_train = np.array(y_train)
y_test = np.array(y_test)

dense1 = LayerDense(784,64)
activation1 = ReLU()

dense2 = LayerDense(64,16)
activation2 = ReLU()

dense3 = LayerDense(16,10)
activation3_loss = ActivationSoftMaxCrossCatEntLoss()

Adam = AdamOptimiser(decay=1e-5,learning_rate=0.02)



# #
# # Show some random training and test images 
# #
# images_2_show = []
# titles_2_show = []
# for i in range(0, 10):
#     images_2_show.append(x_train[i])
#     titles_2_show.append('training image [' + str(i) + '] = ' + str(y_train[i]))    

# for i in range(0, 5):
#     r = random.randint(1, 10000)
#     images_2_show.append(x_test[i])        
#     titles_2_show.append('test image [' + str(i) + '] = ' + str(y_test[i]))    

# show_images(images_2_show, titles_2_show)
# plt.show()




best_loss = 999.
for epoch in range(600):
    dense1.forward(X_train)
    activation1.forward(dense1.output)
    dense2.forward(activation1.output)
    activation2.forward(dense2.output)
    dense3.forward(activation2.output)
    loss = activation3_loss.forward(dense3.output,y_train)

    if loss < best_loss:
        best_loss = loss
        l1w = dense1.weights.copy()
        l1b = dense1.bias.copy()
        l2w = dense2.weights.copy()
        l2b = dense2.bias.copy()
        l3w = dense3.weights.copy()
        l3b = dense3.bias.copy()
        #print("new lowest loss:", loss, "epoch:",epoch)

    #calculating accuracy 
    predictions = np.argmax(activation3_loss.output, axis = 1)


    #counts how many predictions are correct and finds mean correctness(accuracy)
    accuracy = np.mean(predictions==y_train)
    if epoch % 10 == 0:
        print("epoch",epoch,"acc:", accuracy, "loss:", loss, "lr:", Adam.current_learning_rate)

#backward pass
    activation3_loss.backward(activation3_loss.output,y_train)
    dense3.backward(activation3_loss.dinputs)
    activation2.backward(dense3.dinputs)
    dense2.backward(activation2.dinputs)
    activation1.backward(dense2.dinputs)
    dense1.backward(activation1.dinputs)
    
    Adam.preUpdate()
    Adam.update(dense1)
    Adam.update(dense2)
    Adam.update(dense3)
    Adam.postUpdate()


with open("final_weights_biases.txt", "w") as f:
    f.write("Dense1 Weights:\n")
    np.savetxt(f, l1w, fmt="%.6f")
    f.write("\nDense1 Biases:\n")
    np.savetxt(f, l1b, fmt="%.6f")

    f.write("\nDense2 Weights:\n")
    np.savetxt(f, l2w, fmt="%.6f")
    f.write("\nDense2 Biases:\n")
    np.savetxt(f, l2b, fmt="%.6f")

    f.write("\nDense3 Weights:\n")
    np.savetxt(f, l3w, fmt="%.6f")
    f.write("\nDense3 Biases:\n")
    np.savetxt(f, l3b, fmt="%.6f")


#test data
dense1.forward(X_test)
activation1.forward(dense1.output)
dense2.forward(activation1.output)
activation2.forward(dense2.output)
dense3.forward(activation2.output)
loss = activation3_loss.forward(dense3.output,y_test)

#calculating accuracy 
predictions = np.argmax(activation3_loss.output, axis = 1)


#counts how many predictions are correct and finds mean correctness(accuracy)
accuracy = np.mean(predictions==y_test)
print("test data///// acc:", accuracy, "loss:", loss)


