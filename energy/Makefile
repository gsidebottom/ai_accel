CC = clang
CFLAGS = -O2 -Wall -Wextra
LIBS = -framework CoreFoundation -framework IOKit -lIOReport

all: build/ioenergy build/libioenergy.dylib

build/ioenergy: ioenergy.c
	mkdir -p build && $(CC) $(CFLAGS) -DIOENERGY_MAIN -o $@ $< $(LIBS)

build/libioenergy.dylib: ioenergy.c
	mkdir -p build && $(CC) $(CFLAGS) -dynamiclib -o $@ $< $(LIBS)

clean:
	rm -rf build
