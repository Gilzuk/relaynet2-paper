MEMORY
{
  ROM (rx)  : ORIGIN = 0x80000000, LENGTH = 4M
  RAM (rwx) : ORIGIN = 0x80400000, LENGTH = 4M
}
SECTIONS
{
  .text : { KEEP(*(.vec)) *(.text*) *(.rodata*) *(.srodata*) } > ROM
  .ARM.exidx : { *(.ARM.exidx*) } > ROM
  .data : { _sdata = .; *(.data*) *(.sdata*) . = ALIGN(4); _edata = .; } > RAM AT > ROM
  _sidata = LOADADDR(.data);
  .bss (NOLOAD) : { _sbss = .; *(.bss*) *(.sbss*) *(COMMON) . = ALIGN(4); _ebss = .; } > RAM
  end = .;
  _stack = ORIGIN(RAM) + LENGTH(RAM);
}
