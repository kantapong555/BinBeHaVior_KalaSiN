'''
นำเข้าไลบรารีที่จำเป็นสำหรับการประมวลผลภาพและการสร้างโมเดล CNN
'''
import os
import numpy as np # สำหรับจัดการอาเรย์ตัวเลข
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator # สำหรับการแปลงภาพและเตรียมข้อมูลภาพ
from tensorflow.keras import layers, models # สำหรับสร้างเลเยอร์และโมเดล CNN
from tensorflow.keras.callbacks import EarlyStopping # **(ใหม่) สำหรับหยุดการเทรนเมื่อความแม่นยำไม่เพิ่มขึ้น**
from tensorflow.keras.utils import load_img, img_to_array

# กำหนด Path การทำงาน
# โปรดตรวจสอบว่า Path นี้คือโฟลเดอร์เดียวกับที่คุณรันโค้ด
# os.chdir(r"c:\Users\stude\Downloads\VsualCode Studio\sqlite_demo\bbhv_website")
# ใช้ Path สัมพัทธ์ 'dataset' หากไฟล์นี้ถูกรันจากโฟลเดอร์แม่

base_dir = r"c:\Users\stude\Downloads\VsualCode Studio\sqlite_demo\bbhv_website\dataset"

# ------------------------------------
# 1. เตรียมข้อมูลภาพ และ Data Augmentation
# ------------------------------------
datagen = ImageDataGenerator(
    rescale = 1./255, # ปรับค่าพิกเซลให้อยู่ในช่วง 0–1
    validation_split = 0.2, # แบ่งข้อมูล 20% สำหรับ Validation
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest"  
)

# เตรียมข้อมูลเทรน
train = datagen.flow_from_directory(
    base_dir,
    target_size = (128,128),
    batch_size = 32,
    class_mode = 'categorical',
    subset = 'training'
)
# เตรียมข้อมูล validation
val = datagen.flow_from_directory(
    base_dir,
    target_size = (128,128),
    batch_size = 32,
    class_mode = 'categorical',
    subset = 'validation'
)

# ------------------------------------
# 2. สร้างโมเดล CNN และเพิ่ม DROPOUT
# ------------------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(128, (3,3), activation='relu'), # เพิ่ม Layer เพื่อให้โมเดลซับซ้อนขึ้น
    layers.MaxPooling2D(2,2),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    
    # **(ใหม่) A. เพิ่ม Dropout Layer (20%)**
    layers.Dropout(0.2), 
    
    layers.Dense(train.num_classes, activation='softmax',)
])

# คอมไพล์โมเดล
model.compile(optimizer='adam',loss='categorical_crossentropy', metrics=['accuracy'])

# ------------------------------------
# 3. กำหนด Early Stopping Callback
# ------------------------------------
# **(ใหม่) B. กำหนด Early Stopping**
# Monitor: val_accuracy (ตรวจสอบความแม่นยำในชุดข้อมูล Validation)
# Patience=5: หากค่า val_accuracy ไม่ดีขึ้นเลยเป็นเวลา 5 รอบ (Epochs) ให้หยุดเทรน
early_stopping = EarlyStopping(
    monitor='val_accuracy', 
    patience=5, 
    restore_best_weights=True # กลับไปใช้ weights ของรอบที่ดีที่สุด
)

# ------------------------------------
# 4. เริ่มเทรนโมเดล (พร้อม Callbacks)
# ------------------------------------
print("--- เริ่มการเทรนโมเดล ---")
history = model.fit(
    train, 
    validation_data=val, 
    epochs=100, # เพิ่มจำนวน epochs สูงสุด เพราะ EarlyStopping จะหยุดเอง
    callbacks=[early_stopping] # **(ใหม่) ใส่ callback เข้าไปใน model.fit()**
)

# บันทึกโมเดลที่เทรนเสร็จสมบูรณ์
model.save("waste_classifier.h5")
print("\n--- โมเดล 'waste_classifier.h5' ถูกบันทึกแล้ว ---")

# (ลบโค้ดโหลดภาพ Tomato_leaf.png ออกเพื่อให้โค้ดนี้ใช้สำหรับการเทรนโดยสมบูรณ์)

