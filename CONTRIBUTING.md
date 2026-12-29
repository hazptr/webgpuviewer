# Contributing

Pull requests are welcome. For rendering bugs, open an issue with your device,
its Android version, and the page and filters that show it.

## Building and testing

See [Building](README.md#building) in the README. CI builds the library and runs
the JVM unit tests:

```sh
./gradlew :library:build
```

It doesn't run the native tests or draw anything. If you change
`library/src/main/cpp`, run `scripts/test-native.sh`, which needs Linux, a C++
compiler and a JDK. If you change rendering, try it on a device, and say which
device and what you checked.
