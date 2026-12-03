//go:build (linux && cgo) || windows

package discover

import (
	"os"
	"runtime"
	"testing"
	"time"
)

func TestNativeProbeOpenCLBackend(t *testing.T) {
	directory := t.TempDir()
	if timeout := nativeProbeTimeoutFor([]string{directory}); timeout != 15*time.Second {
		t.Fatalf("timeout without OpenCL = %v, want 15s", timeout)
	}
	backend := ggmlLibraryFile(directory, "ggml-opencl")
	if err := os.WriteFile(backend, nil, 0600); err != nil {
		t.Fatal(err)
	}
	files := nativeProbeBackendFiles([]string{directory, directory})
	if len(files) != 1 || files[0] != backend {
		t.Fatalf("backend files = %v, want [%s]", files, backend)
	}
	if library := ggmlProbeLibraryName("opencl"); library != "OpenCL" {
		t.Fatalf("library = %q, want OpenCL", library)
	}
	timeout := 15 * time.Second
	if runtime.GOOS == "windows" {
		timeout = 90 * time.Second
	}
	if got := nativeProbeTimeoutFor([]string{directory}); got != timeout {
		t.Fatalf("timeout with OpenCL = %v, want %v", got, timeout)
	}
}
