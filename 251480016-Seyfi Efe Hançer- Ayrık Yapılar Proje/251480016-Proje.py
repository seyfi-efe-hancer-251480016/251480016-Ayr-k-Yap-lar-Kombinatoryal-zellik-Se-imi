import itertools #karmaşık dögülerde zamanı azaltmak ve performans arttırmak için kullanılır. Bu projede listedeki tüm alt kümeleri hesaplamak için kullanılmıştır.
import time #zaman hesaplamak için kullanılan kütüphane
from sklearn.datasets import load_iris #iris veri seti
from sklearn.datasets import load_wine #wine veri seti
from sklearn.model_selection import train_test_split #Veri setlerini modülü eğitmek ve test etmek üzere ikiye ayırmayı sağlayan modül.
from sklearn.neighbors import KNeighborsClassifier # Bir veriye en yakın olan veriler üerinden veri hakkında tahminde bulunur.
from sklearn.metrics import accuracy_score, f1_score #doğruluk ve f1-score hesaplamayı sağlayan modül.
n = []
feature_names = []
choice = ""

# Iris Veri Setini Yükleme (n = 4 özellik)
def iris():
    global X_train,X_test, y_train, y_test,n,feature_names
    data_iris = load_iris()
    X1, y1 = data_iris.data, data_iris.target
    feature_names = list(data_iris.feature_names)
    n = len(feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X1, y1, test_size=0.3, random_state=42, stratify=y1
    )
# Wine Veri Setini Yükleme (n = 4 özellik)
def wine():
    global X_train,X_test, y_train, y_test,n,feature_names
    data_wine = load_wine()
    X, y = data_wine.data[:, :4], data_wine.target
    feature_names = list(data_wine.feature_names[:4])
    n = len(feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
    )

while True: # Veri seti seçimi
    choice = input('Hangi veri setini kullanmak istersiniz?:(Iris/Wine)')
    choice =choice.lower()
    if choice == "iris" or choice == "1":
        iris()
        choice = "Iris"
        break
    elif choice == "wine" or choice == "2":
        wine()
        choice = "Wine"
        break
    else:
        print("Lütfen yazınızı düzeltiniz.")

print(f"Veri Seti: {choice} | Özellik Sayısı (n): {n} | Toplam Alt Küme (2^n - 1): {(2**n) - 1}")
print("-" * 78)

def evaluate_subset(indices): #Şeçilen özelliklerin accuracy score ve f1 score özelliklerini hesaplar.
    if not indices:
        return 0.0, 0.0
    clf = KNeighborsClassifier(n_neighbors=3)
    clf.fit(X_train[:, indices], y_train) # Seçilen özelliklerle en yakın komşuların özelliklerini bulur.
    y_pred = clf.predict(X_test[:, indices]) # Seçilen verilerden bir sonraki veri hakkında tahminde bulunur.
    accuracy = accuracy_score(y_test, y_pred) # Özelliğin içindeki verilerle yapılan tahminin toplam tahminler içindeki doğruluk oranıdır. (1 üzerinden gösterilir.)
    f1 = f1_score(y_test, y_pred, average="weighted") # Modelin performansını hesaplar.(1: En iyi 0: En kötü)
    return accuracy, f1

# 2.EXHAUSTIVE SEARCH (Tüm özellik kombinasyonlarını değerlendirerek en iyi olanını seçer. Her zaman en iyi accuracy score verir ancak daha çok veri işlendiği için pratik değildir.)
start_time = time.time()
ex_best_accuracy = 0.0
ex_best_f1 = 0.0
ex_best_subset = []
ex_evaluated = 0

for r in range(1, n + 1):
    for subset in itertools.combinations(range(n), r):
        idx = list(subset)
        accuracy, f1 = evaluate_subset(idx)
        ex_evaluated += 1 # Her gezilen değer için 1 artar.
        if accuracy > ex_best_accuracy or (accuracy == ex_best_accuracy and f1 > ex_best_f1): # Eğer mevcut en iyiden daha iyi bir sonuç bulunursa o sonucu yeni en iyi yapar.
            ex_best_accuracy = accuracy
            ex_best_f1 = f1
            ex_best_subset = idx

ex_time = time.time() - start_time # Geçen zaman hesaplanır.

# 3.GREEDY SEARCH (Özelliklerden en iyi olanıyla başlayıp diğer özelliklerle kombinasyonlar deneyerek en iyi sonuca ulaşmaya çalışır. Tüm özellik kombinasyonları denenmediği için exhaustive searchden daha hızlı ve rahat çalışır ancak her zaman en iyi özelliği bulma garantisini vermez.)
start_time = time.time()
gr_subset = []
remaining = list(range(n))
gr_best_accuracy = 0.0
gr_best_f1 = 0.0
gr_evaluated = 0

for i in range(n):
    best_feat = None
    best_step_acc = gr_best_accuracy
    best_step_f1 = gr_best_f1
    for feat in remaining: # Her seferinde eğer özellik eklenince elde edilen sonuç daha iyiyse özellik eklenir. Kalan özelliklerde dönülmeye devam eder. Daha iyi bir sonuca ulaşılamayınca durur. 
        candidate = gr_subset + [feat]
        accuracy, f1 = evaluate_subset(candidate)
        gr_evaluated += 1 # Her gezilen değer için 1 artar.
        if accuracy > best_step_acc or (accuracy == best_step_acc and f1 > best_step_f1):
            best_step_acc = accuracy
            best_step_f1 = f1
            best_feat = feat
    if best_feat is not None:
        gr_subset.append(best_feat)
        remaining.remove(best_feat)
        gr_best_accuracy = best_step_acc
        gr_best_f1 = best_step_f1
    else:
        break

gr_time = time.time() - start_time # Geçen zaman hesaplanır.

# 4.BRANCH AND BOUND (Tüm özellikler ile başlayıp bir özelliği çıkarıp tek özellikli köke ulaşırız,sonra diğer dallardan daha düşük olanları ve alt kümelerini eleriz.En budayacak dal kalmadığında sonuca olaşmış oluruz.Kesin sonuca ulaşma garantisi verip tüm kombinasyonlara bakılmaz.)
# NOT: Bu yöntemin kullanılabilmesi için kriter fonksiyonu monoton olmalıdır. (Özellik çıkarmak değeri artırmamalı!)
start_time = time.time()
bb_best_accuracy = 0.0
bb_best_f1 = 0.0
bb_best_subset = []
bb_evaluated = 0
bb_pruned = 0
single_accuracy = {}
# Tekil özellik skoru seçer (üst sınır hesabı için)
for i in range(n):
    accuracy_i, _ = evaluate_subset([i])
    single_accuracy[i] = accuracy_i
    bb_evaluated += 1 # Her gezilen değer için 1 artar.

def upper_bound(current_accuracy, remaining_indices): # Mevcut doğruluk veya kalan en iyi tekil özellik doğruluğundan yola çıkarak üst sınır hesaplar.
    if not remaining_indices:
        return current_accuracy
    best_rem = max(single_accuracy[i] for i in remaining_indices)
    return min(1.0, max(current_accuracy, best_rem) + 0.02 * len(remaining_indices))

def branch_and_bound(start_index, current_subset): # Bir özelliği çıkarınca eğer sonuç mevcut en iyiden daha küçükse alt sonuçlar daha iyi olmayacağı için gezilmez.
    global bb_best_accuracy, bb_best_f1, bb_best_subset, bb_evaluated, bb_pruned

    if current_subset:
        accuracy, f1 = evaluate_subset(current_subset)
        bb_evaluated += 1

        if accuracy > bb_best_accuracy or (accuracy == bb_best_accuracy and f1 > bb_best_f1):
            bb_best_accuracy = accuracy
            bb_best_f1 = f1
            bb_best_subset = list(current_subset)

        remaining_candidates = list(range(start_index, n))
        ub = upper_bound(accuracy, remaining_candidates)

        if ub < bb_best_accuracy:
            bb_pruned += 1
            return

    for i in range(start_index, n):
        current_subset.append(i)
        branch_and_bound(i + 1, current_subset)
        current_subset.pop()


branch_and_bound(0, [])
bb_time = time.time() - start_time # Geçen zaman hesaplanır.

# 5. KARŞILAŞTIRMA TABLOSU
print(f"{'Algoritma':<20} | {'Accuracy':<8} | {'F1-Score':<8} | {'Süre (sn)':<10} | {'Değerlendirilen'}")
print("-" * 78)
print(f"{'Exhaustive Search':<20} | {ex_best_accuracy:<8.4f} | {ex_best_f1:<8.4f} | {ex_time:<10.6f} | {ex_evaluated}")
print(f"{'Greedy Search':<20} | {gr_best_accuracy:<8.4f} | {gr_best_f1:<8.4f} | {gr_time:<10.6f} | {gr_evaluated}")
print(f"{'Branch and Bound':<20} | {bb_best_accuracy:<8.4f} | {bb_best_f1:<8.4f} | {bb_time:<10.6f} | {bb_evaluated} (Budanan: {bb_pruned})")

print("\nSeçilen Özellikler:")
print("• Exhaustive:", [feature_names[i] for i in ex_best_subset])
print("• Greedy:    ", [feature_names[i] for i in gr_subset])
print("• B&B:       ", [feature_names[i] for i in bb_best_subset])