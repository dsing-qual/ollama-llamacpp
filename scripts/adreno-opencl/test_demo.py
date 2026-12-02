import socket
import unittest

import demo


ALLOCATION_LOG = '''load_tensors: OpenCL model buffer size = 1434.90 MiB
llama_kv_cache_iswa: creating non-SWA KV cache, size = 2048 cells
llama_kv_cache: OpenCL KV buffer size = 12.00 MiB
llama_kv_cache_iswa: creating     SWA KV cache, size = 768 cells
llama_kv_cache: OpenCL KV buffer size = 13.50 MiB
sched_reserve: OpenCL compute buffer size = 26.52 MiB
'''


class DemoTests(unittest.TestCase):
    def test_separate_and_repeated_cache_allocations(self):
        allocations = demo.parse_allocations(ALLOCATION_LOG)
        self.assertEqual(allocations['KV non-SWA'], 12)
        self.assertEqual(allocations['KV SWA'], 13.5)
        self.assertAlmostEqual(sum(allocations.values()), 1486.92)
        self.assertEqual(demo.parse_allocations(ALLOCATION_LOG * 2), allocations)

    def test_latest_load_replaces_previous_allocations(self):
        changed = ALLOCATION_LOG.replace('1434.90', '1400.00')
        self.assertEqual(demo.parse_allocations(ALLOCATION_LOG + changed)['model'], 1400)

    def test_html_escapes_untrusted_prompt(self):
        self.assertEqual(demo.escaped('<script>"unsafe"</script>'), '&lt;script&gt;&quot;unsafe&quot;&lt;/script&gt;')

    def test_memory_units(self):
        self.assertEqual(demo.memory_value('12.0 MiB'), 12 * 1024**2)
        self.assertGreater(demo.memory_value('14.8 GiB'), demo.memory_value('13.3 GiB'))
        with self.assertRaises(ValueError):
            demo.memory_value('unknown')

    def test_occupied_port_rejected(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            with self.assertRaises(OSError):
                demo.ensure_free_port(listener.getsockname()[1])

    def test_generic_opencl_log_is_not_parent_discovery(self):
        phase = {'loaded_models': [{'size_vram': int(1486.92 * 1024**2)}]}
        demo.collect_evidence(phase, 'library=OpenCL name=GPUOpenCL\n' + ALLOCATION_LOG)
        self.assertFalse(phase['parent_opencl'])
        self.assertFalse(phase['gpu_scheduler'])

    def test_fixed_assertions_require_all_six_prompts(self):
        phase = {
            'variant': 'after', 'tests': [{'pass': True}], 'errors': [],
            'full_offload': True, 'allocations_mib': {'KV non-SWA': 12, 'KV SWA': 13.5},
            'unload': {'done': True}, 'models_after_unload': [], 'cleanup_complete': True,
            'parent_device_count': 1, 'parent_opencl': True, 'gpu_scheduler': True,
            'memory_accounted': True, 'memory_recovered': True,
            'native_devices': [{'library': 'OpenCL', 'name': 'GPUOpenCL', 'index_matches_backend': True, 'total_memory': 1}],
        }
        demo.assertions(phase)
        self.assertFalse(phase['pass'])
        self.assertFalse(phase['assertions']['six_correctness_checks'])


if __name__ == '__main__':
    unittest.main()
