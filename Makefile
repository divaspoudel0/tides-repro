all:
	bash scripts/build.sh

clean:
	rm -rf build bin

.PHONY: all clean
