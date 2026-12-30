# Author: kelexine <https://github.com/kelexine>
# Date: 2026-12-30
# Purpose: Release build, check, test, and lint wrapper for the native Blood Quip-1M engine.

BLOOD ?= blood
BLOOD_CPU ?= native
OPT ?= 3

HAS_LLD := $(shell command -v ld.lld >/dev/null 2>&1 && echo yes || echo no)
ifeq ($(HAS_LLD),yes)
  LTO ?= thin
else
  LTO ?= off
endif

SRC = package.blood $(wildcard src/*.blood)

all: quip

quip: $(SRC)
	BLOOD_CPU=$(BLOOD_CPU) $(BLOOD) build --release --opt $(OPT) --lto $(LTO) -o $@

check:
	$(BLOOD) check --all-errors

test:
	$(BLOOD) test

lint:
	$(BLOOD) lint

clean:
	rm -f quip

.PHONY: all check test lint clean
