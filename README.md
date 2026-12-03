# Neural Network Lab Pro

Android cihazlarda sinir ağı modellerini doğrudan telefon üzerinde kurmak, eğitmek ve değerlendirmek için geliştirilmiş bir mobil laboratuvar.

## Özellikler

- C++17 standardında derlenen, cihaz üzerinde çalışan sinir ağı motoru (harici ML kütüphanesi kullanılmaz)
- Linear, ReLU, Sigmoid, Tanh ve Softmax katmanları
- Sınıflandırma (cross-entropy) ve regresyon (MSE) görevleri
- SGD, Momentum ve Adam optimize edicileri
- CSV içe aktarma: otomatik ayırıcı algılama, hedef sütun seçimi, standard/minmax/none ölçekleme ve maksimum örnek sınırı
- MNIST IDX formatında görüntü ve etiket dosyası içe aktarma
- Eğitim ayarları: epoch, batch boyutu, öğrenme oranı, doğrulama oranı ve tohum
- Canlı kayıp ve doğruluk grafikleri
- Eğitimi duraklatma, devam ettirme ve durdurma
- Checkpoint kaydetme ve deney geçmişi (SQLite)
- Tahmin, değerlendirme ve sayısal gradyan kontrolü
- Görsel katman düzenleyici veya JSON ile model oluşturma
- Otomatik model kurma
- İnternet bağlantısı olmadan çalışma

## Teknolojiler

- Kotlin 1.9.24
- Jetpack Compose (Material 3)
- C++17 (Android NDK r25, clang 14)
- JNI
- SQLite (`android.database.sqlite`)
- Gradle 8.7 / Android Gradle Plugin 8.5.2

## Derleme

```bash
git clone https://github.com/Mrtzl/Neural-Network-Lab-Pro.git
cd Neural-Network-Lab-Pro
./gradlew assembleDebug
```

APK çıktısı: `app/build/outputs/apk/debug/app-debug.apk`

Depoda `arm64-v8a` için derlenmiş `libnnlab.so` bulunur; APK oluştururken NDK gerekmez. C++ kaynaklarını yeniden derlemek için `app/src/main/cpp/CMakeLists.txt` kullanılabilir (NDK ve CMake gerekir).

## Testler

Motor testleri `tests/native_test.cpp` içinde bulunur:

```bash
g++ -std=c++17 -O2 -I app/src/main/cpp/engine \
  tests/native_test.cpp \
  app/src/main/cpp/engine/tensor.cpp \
  app/src/main/cpp/engine/nn.cpp \
  app/src/main/cpp/engine/dataset.cpp \
  app/src/main/cpp/engine/model.cpp \
  -o /tmp/nnlab_test
/tmp/nnlab_test
```

## Gereksinimler

- Android 8.0 (API 26) veya üzeri
- ARM64 (arm64-v8a)
- JDK 17
- Android SDK 34
- Gradle 8.7 (wrapper ile birlikte gelir)

## Gizlilik

Model eğitimi, veri işleme ve deney kayıtları tamamen cihaz üzerinde yapılır. Uygulamanın internet izni yoktur; veri setleri, modeller ve deneyler cihazdan dışarı gönderilmez.

## Lisans

Projenin özgün kodu MIT lisansı altında sunulmaktadır. Kullanılan üçüncü taraf kütüphaneler ise kendi lisans koşullarına tabidir.

Daha fazla bilgi için `THIRD_PARTY_NOTICES.md` dosyasını inceleyebilirsiniz. Apache 2.0 lisans metni `third_party/APACHE_2.0_LICENSE` dosyasında yer alır.
