from setuptools import Extension, setup


setup(
    ext_modules=[
        Extension(
            "fragmenta._core",
            sources=["src/fragmenta/_core.c"],
            extra_compile_args=["-O3", "-std=c11"],
        )
    ]
)
