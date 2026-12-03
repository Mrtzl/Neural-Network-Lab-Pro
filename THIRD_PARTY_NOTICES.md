# Üçüncü Taraf Bildirimleri

Neural Network Lab Pro, aşağıdaki üçüncü taraf bileşenleri kullanır. Bu
bileşenler kendi lisans koşullarına tabidir. Projenin özgün kodu (Kotlin/Java
arayüzü ve C++ motoru) kök dizindeki [`LICENSE`](LICENSE) dosyasında belirtilen
**MIT** lisansı altındadır.

Aşağıdaki çalışma zamanı ve derleme bağımlılıklarının tamamı **Apache License
2.0** altındadır. Tam lisans metni
[`third_party/APACHE_2.0_LICENSE`](third_party/APACHE_2.0_LICENSE) dosyasındadır.

> Bu envanter, 3 Aralık 2026 tarihinde `./gradlew :app:dependencies`
> (`releaseRuntimeClasspath` ve `debugRuntimeClasspath`) çıktısından
> derlenmiştir. Sürümler Gradle tarafından çözümlenen gerçek sürümlerdir.

## Çalışma Zamanı Bağımlılıkları (release)

### AndroidX Core / Activity / Lifecycle

| Grup | Bileşen | Sürüm | Lisans |
| --- | --- | --- | --- |
| androidx.core | core, core-ktx | 1.13.1 | Apache 2.0 |
| androidx.activity | activity, activity-ktx, activity-compose | 1.9.0 | Apache 2.0 |
| androidx.lifecycle | lifecycle-common, lifecycle-common-java8, lifecycle-common-jvm | 2.8.0 | Apache 2.0 |
| androidx.lifecycle | lifecycle-runtime, lifecycle-runtime-android, lifecycle-runtime-ktx, lifecycle-runtime-ktx-android | 2.8.0 | Apache 2.0 |
| androidx.lifecycle | lifecycle-viewmodel, lifecycle-viewmodel-android, lifecycle-viewmodel-ktx, lifecycle-viewmodel-savedstate | 2.8.0 | Apache 2.0 |
| androidx.lifecycle | lifecycle-livedata-core, lifecycle-process | 2.8.0 | Apache 2.0 |
| androidx.arch.core | core-common, core-runtime | 2.2.0 | Apache 2.0 |
| androidx.savedstate | savedstate, savedstate-ktx | 1.2.1 | Apache 2.0 |
| androidx.annotation | annotation, annotation-jvm | 1.8.0 | Apache 2.0 |
| androidx.annotation | annotation-experimental | 1.4.0 | Apache 2.0 |
| androidx.collection | collection, collection-jvm, collection-ktx | 1.4.0 | Apache 2.0 |
| androidx.concurrent | concurrent-futures | 1.1.0 | Apache 2.0 |
| androidx.interpolator | interpolator | 1.0.0 | Apache 2.0 |
| androidx.autofill | autofill | 1.0.0 | Apache 2.0 |
| androidx.customview | customview-poolingcontainer | 1.0.0 | Apache 2.0 |
| androidx.emoji2 | emoji2 | 1.3.0 | Apache 2.0 |
| androidx.profileinstaller | profileinstaller | 1.3.1 | Apache 2.0 |
| androidx.startup | startup-runtime | 1.1.1 | Apache 2.0 |
| androidx.tracing | tracing | 1.0.0 | Apache 2.0 |
| androidx.versionedparcelable | versionedparcelable | 1.1.1 | Apache 2.0 |

### Jetpack Compose

| Grup | Bileşen | Sürüm | Lisans |
| --- | --- | --- | --- |
| androidx.compose | compose-bom (yalnız sürüm yönetimi) | 2024.06.00 | Apache 2.0 |
| androidx.compose.ui | ui, ui-android, ui-graphics, ui-graphics-android | 1.6.8 | Apache 2.0 |
| androidx.compose.ui | ui-text, ui-text-android, ui-unit, ui-unit-android, ui-geometry, ui-geometry-android, ui-util, ui-util-android | 1.6.8 | Apache 2.0 |
| androidx.compose.ui | ui-tooling-preview, ui-tooling-preview-android | 1.6.8 | Apache 2.0 |
| androidx.compose.foundation | foundation, foundation-android, foundation-layout, foundation-layout-android | 1.6.8 | Apache 2.0 |
| androidx.compose.animation | animation, animation-android, animation-core, animation-core-android | 1.6.8 | Apache 2.0 |
| androidx.compose.runtime | runtime, runtime-android, runtime-saveable, runtime-saveable-android | 1.6.8 | Apache 2.0 |
| androidx.compose.material3 | material3, material3-android | 1.2.1 | Apache 2.0 |
| androidx.compose.material | material-icons-core, material-icons-core-android, material-ripple, material-ripple-android | 1.6.8 | Apache 2.0 |

### Kotlin ve Yardımcı Kütüphaneler

| Grup | Bileşen | Sürüm | Lisans |
| --- | --- | --- | --- |
| org.jetbrains.kotlin | kotlin-stdlib, kotlin-stdlib-common | 1.9.24 | Apache 2.0 |
| org.jetbrains.kotlin | kotlin-stdlib-jdk7, kotlin-stdlib-jdk8 | 1.8.20 | Apache 2.0 |
| org.jetbrains.kotlinx | kotlinx-coroutines-core, kotlinx-coroutines-core-jvm | 1.7.3 | Apache 2.0 |
| org.jetbrains.kotlinx | kotlinx-coroutines-android, kotlinx-coroutines-bom | 1.7.3 | Apache 2.0 |
| org.jetbrains | annotations | 23.0.0 | Apache 2.0 |
| com.google.guava | listenablefuture | 1.0 | Apache 2.0 |

## Yalnızca Debug Derlemesinde Bulunanlar

Bu bileşenler `debugImplementation` kapsamındadır ve release APK'ya girmez:

| Grup | Bileşen | Sürüm | Lisans |
| --- | --- | --- | --- |
| androidx.compose.ui | ui-tooling, ui-tooling-android, ui-tooling-data, ui-tooling-data-android | 1.6.8 | Apache 2.0 |
| androidx.compose.material | material, material-android | 1.6.8 | Apache 2.0 |

## Yalnızca Derleme Zamanında Kullanılanlar

Bu araçlar uygulama paketine dahil edilmez:

| Bileşen | Sürüm | Lisans |
| --- | --- | --- |
| Android Gradle Plugin | 8.5.2 | Apache 2.0 |
| Gradle Wrapper | 8.7 | Apache 2.0 |
| Kotlin Android Gradle Plugin | 1.9.24 | Apache 2.0 |
| Compose Compiler Gradle Plugin | 1.5.14 | Apache 2.0 |
| Android NDK (başlıklar ve araç zinciri) | — | Apache 2.0 |
| LLVM libc++ (statik bağlı) | NDK ile birlikte | Apache 2.0 + LLVM Exception |

## Yerel (Native) Bileşen

- `app/src/main/cpp/engine/` altındaki C++ motoru ve `engine/json.h` içindeki
  JSON ayrıştırıcısı bu projeye ait özgün koddur; harici bir C++ kütüphanesi
  kullanılmaz.
- `app/src/main/jniLibs/arm64-v8a/libnnlab.so`, bu projenin C++ kaynaklarından
  Android NDK ile derlenmiştir. Çalışma zamanında yalnızca Android sistem
  kütüphanelerine (`liblog`, `libm`, `libc`) bağlıdır; C++ çalışma zamanı
  (libc++) statik olarak gömülüdür.

## Lisans Metinleri

- Apache License 2.0 (tüm AndroidX, Kotlin, kotlinx ve Guava bileşenleri için):
  [`third_party/APACHE_2.0_LICENSE`](third_party/APACHE_2.0_LICENSE)
- LLVM Exception (libc++ için Apache 2.0 eki):
  [`third_party/LLVM_EXCEPTION.txt`](third_party/LLVM_EXCEPTION.txt)
- Projenin kendi MIT lisansı: [`LICENSE`](LICENSE)

İncelenen AndroidX, Kotlin ve Guava eserlerinde ayrı bir `NOTICE` dosyası
bulunmamaktadır; bu nedenle Apache 2.0'ın 4(d) maddesi kapsamında aktarılacak
ek bir bildirim metni yoktur.
