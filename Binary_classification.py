import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
X = X / 255.0
y = y.astype(int)

def Relu(x):
  return np.maximum(0,x)

def d_relu(x):
    return (x > 0).astype(float)

def sigmoid(x):
  x = np.clip(x, -500, 500)
  return 1/(1+np.exp(-x))

def d_sigmoid(x):
  return x*(1-x)

def mse(y_pred , y):
  return np.mean((y_pred -y )**2)

# Filtra cifre 0 e 1
mask = (y == 0) | (y == 1)
X = X[mask]
y = y[mask].reshape(-1, 1)

#train_test_split
X_train , X_test ,y_train,y_test= train_test_split(X,y,test_size=0.2 ,random_state=42)

# inizializzazione rete neurale
input=784
hidden_layer=64
output=1

w1=np.random.randn(input , hidden_layer)*0.1
b1=np.zeros(1,hidden_layer)

w2=np.random.randn(hidden_layer , output)*0.1
b2=np.zeros(1,output)

Lr=0.1
epochs=100

for i in range(epochs):

  z1=np.dot(X_train , w1) + b1 # le colonne di x1 sono uguali alle righe di w1
  a1=Relu(z1)

  z2=np.dot(a1, w2) + b2
  a2=sigmoid(z2)

  loss=mse(a2,y_train)

  # backpropagation
  dz2 =(a2-y_train) *d_sigmoid(a2) 
  dw2=np.dot(a1.T,dz2)
  db2=np.sum(dz2,axis=0,keepdims=True)

  da1 = np.dot(dz2,w2.T)
  dz1 = da1 *d_relu(a1)
  dW1 = np.dot(X_train.T,dz1)
  db1 = np.sum(dz1,axis=0,keepdims=True)

    # Aggiornamento pesi
  w2 -= Lr * dw2
  b2 -= Lr * db2
  w1 -= Lr * dW1
  b1 -= Lr * db1

  if epochs % 20 == 0 or epochs == epochs - 1:
    pred_train = (a2 > 0.5).astype(int)
    acc_train = np.mean(pred_train == y_train)
    print(f"Epoch {epochs:3d} - Loss: {loss:.4f} - Accuracy: {acc_train:.4f}")

# Predizione finale
def predict(X):
    a1 = Relu(np.dot(X, w1) + b1)
    a2 = sigmoid(np.dot(a1, w2) + b2)
    return (a2 > 0.5).astype(int)

# accuratezza 
y_pred = predict(X_test)
acc_test = np.mean(y_pred == y_test)
print(f"\n✅ Test Accuracy: {acc_test:.4f}")





