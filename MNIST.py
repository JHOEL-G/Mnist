import tensorflow_datasets as tfds
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

(ds_train, ds_test), ds_info = tfds.load(
    'mnist',
    split = ['train[:80%]', 'train[80%:]'],
    as_supervised= True,
    with_info=True
)

def preprocessing(img, label):
    img = tf.image.resize(img, (28, 28))
    img = tf.cast(img, tf.float32)/255.0
    return img, label

train_ds = ds_train.map(preprocessing).shuffle(10000).batch(32).prefetch(1)
test_ds = ds_test.map(preprocessing).batch(32).prefetch(1)

for imgs, labels in train_ds.take(1):
    for i in range(6):
        plt.subplot(2,3, i+1)
        plt.imshow(imgs[i])
        plt.title(np.array(labels[i]))
        plt.axis('off')

model = tf.keras.models.Sequential ([
    #inicio de reconocimiento de caracteristicas espaciales
    tf.keras.layers.Conv2D(32, (3,3), activation = 'relu', input_shape = (28, 28, 1)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3,3), activation = 'relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3,3), activation = 'relu'),
    tf.keras.layers.MaxPooling2D(),
    #inicio de reconocimiento de caracteristicas espaciales
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation = 'relu'),
    tf.keras.layers.Dense(10, activation = 'softmax')
])

model.summary()

model.compile(
    optimizer = 'adam',
    loss = 'sparse_categorical_crossentropy',
    metrics = ['accuracy']
)

history= model.fit(train_ds, epochs=10, validation_data=test_ds)

plt.plot(history.history['accuracy'], label = 'ENTRENAMIENTO')
plt.plot(history.history['val_accuracy'], label = 'VALIDACION')
plt.grid()
plt.legend()
plt.show()

for img, label in test_ds.take(1):
    preds = model.predict(img)
    pred_label = tf.argmax(preds, axis=1)
    plt.imshow(img[1].numpy().squeeze())
    plt.title(f'Predicción: {pred_label[1].numpy()}, Real: {label[1].numpy()}')
    plt.axis('off')
    plt.show()
