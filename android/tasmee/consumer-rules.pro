# The JNI layer (libtasmee.so) finds these by name.
-keep class org.goldenquran.tasmee.TasmeeNative { *; }
-keep class org.goldenquran.tasmee.TasmeeNative$* { *; }
-keepclassmembers class * implements org.goldenquran.tasmee.TasmeeNative$Spans { public *; }
-keepclassmembers class * implements org.goldenquran.tasmee.TasmeeNative$Events { public *; }
