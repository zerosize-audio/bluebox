// Loads a VST3 bundle's binary as a host does and counts its classes' factory.
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
int main(int c, char **v) {
  CFURLRef u = CFURLCreateFromFileSystemRepresentation(0, (const UInt8 *)v[1], strlen(v[1]), 1);
  CFBundleRef b = CFBundleCreate(0, u);
  CFErrorRef e = 0;
  if (!b || !CFBundleLoadExecutableAndReturnError(b, &e)) { if (e) CFShow(e); puts("VST3 LOAD FAIL"); return 1; }
  char (*entry)(CFBundleRef) = CFBundleGetFunctionPointerForName(b, CFSTR("bundleEntry"));
  void *(*fac)(void) = CFBundleGetFunctionPointerForName(b, CFSTR("GetPluginFactory"));
  int ok = entry && entry(b); void *f = fac ? fac() : 0;
  printf("VST3 LOAD OK entry=%d factory=%d\n", ok, f != 0); return !(ok && f);
}
