# Author: kelexine <https://github.com/kelexine>
CC ?= cc
AR ?= ar
UNAME_M := $(shell uname -m)
ifeq ($(filter arm64 aarch64,$(UNAME_M)),$(UNAME_M))
  ARCH ?= -mcpu=native
else ifeq ($(filter x86_64 amd64,$(UNAME_M)),$(UNAME_M))
  ARCH ?= -march=native
else
  ARCH ?=
endif

CFLAGS ?= -O3 $(ARCH)
CFLAGS += -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -fPIC -I.
LIB_SRC = quip_engine.c quip_tools.c quip_metrics.c quip_chat.c
LIB_OBJ = $(LIB_SRC:.c=.o)
HDR     = quip_engine.h quip_tools.h quip_metrics.h quip_chat.h

all: libquip.a quip

%.o: %.c $(HDR)
	$(CC) $(CFLAGS) -c $< -o $@

libquip.a: $(LIB_OBJ)
	$(AR) rcs $@ $^

quip: main.c libquip.a $(HDR)
	$(CC) $(CFLAGS) main.c libquip.a -lm -o $@

test_c: test_c.c libquip.a $(HDR)
	$(CC) $(CFLAGS) test_c.c libquip.a -lm -o $@

test: quip test_c
	./test_c

clean:
	rm -f $(LIB_OBJ) libquip.a quip test_c

.PHONY: all test clean
