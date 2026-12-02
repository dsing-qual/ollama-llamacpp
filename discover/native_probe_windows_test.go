package discover

import (
	"os"
	"path/filepath"
	"testing"
)

func TestNativeProbeOpenCLBackend(t *testing.T) {
	directory := t.TempDir()
	backend := filepath.Join(directory, "ggml-opencl.dll")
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
}
