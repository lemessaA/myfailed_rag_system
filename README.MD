# Java Setup (Maven)

This project contains a minimal Java setup using Maven with a simple Hello World and a JUnit 5 test.

## Prerequisites
- Java 17 (or compatible)
- Maven 3.9+

## Build and Test
```bash
mvn -q -v
mvn -q clean test
```

## Package
```bash
mvn -q clean package
```
The built JAR will be in `target/rt-aaidc-project1-template-1.0.0-SNAPSHOT.jar`.

## Run
```bash
java -cp target/rt-aaidc-project1-template-1.0.0-SNAPSHOT.jar com.example.App
```







