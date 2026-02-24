import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import firebase_admin
from firebase_admin import credentials, firestore
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk

# Initialize Firebase
cred = credentials.Certificate('D:/python/components/credentials.json')
firebase_admin.initialize_app(cred)
db = firestore.client()

# Save user data to Firestore
def save_user_data(user_id, input_data, prediction):
    input_dict = {f'feature_{i}': value for i, value in enumerate(input_data)}
    input_dict['prediction'] = prediction
    doc_ref = db.collection('users').document(user_id)
    doc_ref.set(input_dict)

# Load data from Firestore and display in Treeview
def load_user_data():
    try:
        # Clear existing data in the treeview
        for item in tree.get_children():
            tree.delete(item)
        
        # Load data from Firestore
        docs = db.collection('users').stream()
        
        # Define the order of the fields
        field_order = ['feature_0', 'feature_1', 'feature_2', 'feature_3', 'feature_4',
                        'feature_5', 'feature_6', 'feature_7', 'feature_8', 'feature_9',
                        'feature_10', 'feature_11', 'feature_12', 'prediction']
        
        for doc in docs:
            data = doc.to_dict()
            # Sort the data according to the field_order
            ordered_data = [data.get(field) for field in field_order]
            tree.insert('', tk.END, values=[doc.id] + ordered_data)
    except Exception as e:
        messagebox.showerror('Error', str(e))

# Read and preprocess dataset
file_path = 'D:/python/components/model.csv'        #đường dẫn tới dataset
column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 
                'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 
                'slope', 'ca', 'thal', 'target']    #gán nhãn cho dữ liệu
data = pd.read_csv(file_path, names=column_names)   #sử dụng pandas để đọc dữ liệu đầu vào

data.replace('?', np.nan, inplace=True)             #thay thế các giá trị not a number trong dataset
data = data.astype(float)                           #ép kiểu dữ liệu về dạng float
data.fillna(data.mean(), inplace=True)              #điền các dữ liệu còn thiếu bằng giá trị trung bình

X = data.drop('target', axis=1)                     #chia dữ liệu đầu vào thành mẫu dữ liệu đặc trưng và nhãn mục tiêu
y = data['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50)   #sử dụng 80% mẫu để train và 20% mẫu để test cột target, random_state để chia ngẫu nhiên

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)             #chuẩn hóa dữ liệu đặc trưng sao cho chúng có giá trị trung bình bằng 0 và độ lệch chuẩn bằng 1.
X_test = scaler.fit_transform(X_test)                   

knn = KNeighborsClassifier(n_neighbors=5)           #Chọn K=5 là số điểm lân cận nhất được sử dụng để dự đoán nhãn cho điểm dữ liệu mới
knn.fit(X_train, y_train)                           #huấn luyện mô hình

y_pred = knn.predict(X_test)                        #đầu ra của mô hình là kết quả dự đoán
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

def predict_heart_disease():
    try:
        user_id = entry_user_id.get()
        input_data = [
            float(entry_age.get()),
            float(entry_sex.get()),
            float(entry_cp.get()),
            float(entry_trestbps.get()),
            float(entry_chol.get()),
            float(entry_fbs.get()),
            float(entry_restecg.get()),
            float(entry_thalach.get()),
            float(entry_exang.get()),
            float(entry_oldpeak.get()),
            float(entry_slope.get()),
            float(entry_ca.get()),
            float(entry_thal.get())
        ]
        input_data = np.array(input_data).reshape(1, -1)
        save_data = input_data
        input_data = scaler.transform(input_data)
        prediction = knn.predict(input_data)[0]
        save_user_data(user_id, save_data[0].tolist(), int(prediction))
        
        result = "Không có bệnh" if prediction == 0 else "Có bệnh"
        messagebox.showinfo('Dự đoán', f'Kết quả: {result}')
        
        # Reload data after prediction
        load_user_data()
    except Exception as e:
        messagebox.showerror('Error', str(e))

# Create main window
root = tk.Tk()
root.title('Dự đoán khả năng mắc bệnh tim')
# Set styles
style = ttk.Style()
style.configure("Treeview.Heading", font=("Arial", 12, "bold"))
style.configure("Treeview", font=("Arial", 10), rowheight=25)
style.configure("TLabel", font=("Arial", 12))
style.configure("TButton", font=("Arial", 12))

# Create and place widgets
accuracy_label = ttk.Label(root, text=f'Accuracy: {accuracy:.2f}')
accuracy_label.grid(row=0, column=0, columnspan=2, pady=5)

precision_label = ttk.Label(root, text=f'Precision: {precision:.2f}')
precision_label.grid(row=1, column=0, columnspan=2, pady=5)

recall_label = ttk.Label(root, text=f'Recall: {recall:.2f}')
recall_label.grid(row=2, column=0, columnspan=2, pady=5)

f1_label = ttk.Label(root, text=f'F1 Score: {f1:.2f}')
f1_label.grid(row=3, column=0, columnspan=2, pady=5)

ttk.Label(root, text="User ID").grid(row=4, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Age").grid(row=5, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Sex").grid(row=6, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="CP").grid(row=7, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Trestbps").grid(row=8, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Chol").grid(row=9, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Fbs").grid(row=10, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Restecg").grid(row=11, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Thalach").grid(row=12, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Exang").grid(row=13, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Oldpeak").grid(row=14, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Slope").grid(row=15, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Ca").grid(row=16, column=0, padx=10, pady=5, sticky='e')
ttk.Label(root, text="Thal").grid(row=17, column=0, padx=10, pady=5, sticky='e')

entry_user_id = ttk.Entry(root)
entry_age = ttk.Entry(root)
entry_sex = ttk.Entry(root)
entry_cp = ttk.Entry(root)
entry_trestbps = ttk.Entry(root)
entry_chol = ttk.Entry(root)
entry_fbs = ttk.Entry(root)
entry_restecg = ttk.Entry(root)
entry_thalach = ttk.Entry(root)
entry_exang = ttk.Entry(root)
entry_oldpeak = ttk.Entry(root)
entry_slope = ttk.Entry(root)
entry_ca = ttk.Entry(root)
entry_thal = ttk.Entry(root)

entry_user_id.grid(row=4, column=1, padx=10, pady=5, sticky='w')
entry_age.grid(row=5, column=1, padx=10, pady=5, sticky='w')
entry_sex.grid(row=6, column=1, padx=10, pady=5, sticky='w')
entry_cp.grid(row=7, column=1, padx=10, pady=5, sticky='w')
entry_trestbps.grid(row=8, column=1, padx=10, pady=5, sticky='w')
entry_chol.grid(row=9, column=1, padx=10, pady=5, sticky='w')
entry_fbs.grid(row=10, column=1, padx=10, pady=5, sticky='w')
entry_restecg.grid(row=11, column=1, padx=10, pady=5, sticky='w')
entry_thalach.grid(row=12, column=1, padx=10, pady=5, sticky='w')
entry_exang.grid(row=13, column=1, padx=10, pady=5, sticky='w')
entry_oldpeak.grid(row=14, column=1, padx=10, pady=5, sticky='w')
entry_slope.grid(row=15, column=1, padx=10, pady=5, sticky='w')
entry_ca.grid(row=16, column=1, padx=10, pady=5, sticky='w')
entry_thal.grid(row=17, column=1, padx=10, pady=5, sticky='w')

ttk.Button(root, text='Dự đoán', command=predict_heart_disease).grid(row=18, column=0, columnspan=2, pady=10)

image_path = 'D:/python/components/WHO_logo.png'
img = tk.PhotoImage(file=image_path)
img_resized = img.subsample(3) 
logo_label = ttk.Label(root, image=img_resized, background="#BBDEFB")
logo_label.image = img 
logo_label.place(x=1000, y=200) 

# Treeview to display data from Firestore
columns = ['User ID', 'Age', 'Sex', 'CP', 'Trestbps', 'Chol', 'Fbs', 'Restecg', 'Thalach', 'Exang', 'Oldpeak', 'Slope', 'Ca', 'Thal', 'Prediction']
tree = ttk.Treeview(root, columns=columns, show='headings')
tree.heading('User ID', text='ID')
tree.heading('Age', text='Age')
tree.heading('Sex', text='Sex')
tree.heading('CP', text='CP')
tree.heading('Trestbps', text='Trestbps')
tree.heading('Chol', text='Chol')
tree.heading('Fbs', text='Fbs')
tree.heading('Restecg', text='Restecg')
tree.heading('Thalach', text='Thalach')
tree.heading('Exang', text='Exang')
tree.heading('Oldpeak', text='Oldpeak')
tree.heading('Slope', text='Slope')
tree.heading('Ca', text='Ca')
tree.heading('Thal', text='Thal')
tree.heading('Prediction', text='Prediction')

for col in columns:
    tree.column(col, width=100)

tree.grid(row=19, column=0, columnspan=2, pady=10)

root.configure(background="#BBDEFB")
style.configure("TLabel", background='#BBDEFB')

load_user_data()

root.mainloop()