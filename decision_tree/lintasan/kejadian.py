from pathlib import Path
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import json

ringkas = pd.read_csv("data/fitur_lintasan.csv")
print(ringkas.groupby("outcome").agg(lintasan=("grup","size"), grup=("grup","nunique")))

X = ringkas[["first","last","min","max"]]
y = ringkas.outcome
sesi = ringkas.grup
assert X.notna().all().all() and sesi.notna().all()
print("Jumlah lintasan dan grup sesi yang digunakan:",len(X),sesi.nunique())

model = DecisionTreeClassifier(max_depth=3, class_weight="balanced",random_state=42)
pred = cross_val_predict(model,X,y,groups=sesi,cv=LeaveOneGroupOut())
kelas = ["in","out","none"]
print("Baris = label radar, kolom = hasil model. Urutan:",kelas)
print(confusion_matrix(y,pred,labels=kelas))
print(classification_report(y,pred,labels=kelas,zero_division=0,digits=4))
print("Macro F1 terhadap label otomatis:",round(f1_score(y,pred,average="macro"),4))

Path("model").mkdir(exist_ok=True)
ringkas.assign(prediksi_uji=pred).to_csv("model/hasil_lintasan.csv",index=False)
model.fit(X,y)
print(export_text(model,feature_names=list(X.columns)))
def pohon(model, fitur, simpul=0):
    tree = model.tree_
    if tree.children_left[simpul] < 0:
        return model.classes_.tolist()[tree.value[simpul,0].argmax()]
    return {"fitur":fitur[tree.feature[simpul]],"ambang":float(tree.threshold[simpul]),
            "kurang_atau_sama":pohon(model,fitur,tree.children_left[simpul]),
            "lebih":pohon(model,fitur,tree.children_right[simpul])}
Path("model/lintasan.json").write_text(json.dumps(pohon(model,list(X.columns)),indent=2))
