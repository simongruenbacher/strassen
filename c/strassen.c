#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
// #include <immintrin.h>
#include <time.h>

#define NUM int
#define MERGE(X, Y) (merge_cache[(X)][(Y)])

typedef unsigned int index_t;

const unsigned int LD_CUTOFF = 6;

int debug = 0;

int** merge_cache; // for strassen to work, this needs to be at least 2^LD_CUTOFF x 2^LD_CUTOFF large

void init_merge_cache(unsigned int ld_size) {
    printf("\n initializing merge cache...\n");
    int length = 1 << ld_size;
    merge_cache = malloc(length * sizeof(int*));
    for(int i = 0; i < length; i++) {
        merge_cache[i] = malloc(length * sizeof(int));
        // printf("DEBUG init merge cache: %d, i: %d\n", debug++, i);
        for(int j = 0; j < length; j++) {
            merge_cache[i][j] = 0;
            
                
            // printf("DEBUG init merge cache: %d, i: %d, j: %d\n", debug++, i, j);
            for(int e = 0; e < ld_size; e++) {
                merge_cache[i][j] += ((1 << e) & j) << e;
                merge_cache[i][j] += ((1 << e) & i) << (e + 1);
            }
        }
    }
    printf("\n merge cache initialized.\n");
    
    // printf("DEBUG init merge cache: %d\n", debug++);
    
    assert(MERGE(0, 0) == 0);
    assert(MERGE(1, 0) == 2);
    assert(MERGE(0, 1) == 1);
    assert(MERGE(1, 1) == 3);
}

void free_merge_cache(unsigned int ld_size) {
    assert(merge_cache != NULL);
    int length = 1 << ld_size;
    for(int i = 0; i < length; i++) {
        free(merge_cache[i]);
    }
    free(merge_cache);
}

void from_rows(NUM** rows, NUM* dest, unsigned int ld_size) {
    int length = 1 << ld_size;
    for(int i = 0; i < length; i++) {
        for(int j = 0; j < length; j++) {
            dest[MERGE(i, j)] = rows[i][j];
        }
    }
}

void matrix_mul_rowwise(NUM* a, NUM* b, NUM* dest, unsigned int ld_size) {
    int length = 1 << ld_size;
    for(int i = 0; i < length; i++) {
        for(int j = 0; j < length; j++) {
            for(int k = 0; k < length; k++) {
                dest[i * length + k] += a[i * length + j] * b[j * length + k];
            }
        }
    }
}


void matrix_mul(NUM* a, NUM* b, NUM* dest, unsigned int ld_size) {
    assert(merge_cache != NULL);
    
    int length = 1 << ld_size;
    for(int i = 0; i < length * length; i++) {
        dest[i] = 0;
    }
    for(int i = 0; i < length; i++) {
        for(int j = 0; j < length; j++) {
            for(int k = 0; k < length; k++) {
                int u = MERGE(i,k), v = MERGE(i,j), w = MERGE(j,k); // moved to seperate line for profiling
                dest[u] += a[v] * b[w];
            }
        }
    }
}

void add(NUM* a, NUM* b, NUM* dest, index_t length) { // most expensive operation according to profiling; maybe use simd? -> would need to align along memory blocks ):
    for(int i = 0; i < length; i++) dest[i] = a[i] + b[i];
}
/*
void add_simd(int* a, int* b, int* dest, index_t length) {
    // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#ig_expand=168,269,4367,165,1433,116,4677,4677&ssetechs=SSE&techs=AVX_ALL&cats=Store
    int idx_block = 32 / sizeof(int);
    if(length % idx_block | ((long)a & 31) | ((long)b & 31) | ((long)dest & 31)) { // length too small, or pointers not aligned along blocks: fallback to regular add; TODO: check
        add_simd(a, b, dest, length);
    }
    /*
    for(int i; i < length / idx_block; i++) {
        __m256i va = _mm256_load_maskloadi256(a + i * idx_block);
        __m256i vb = _mm256_load_si256(b + i * idx_block);
        __m256i vs = _mm256_add_epi32(va, vb);
        _mm256_maskstore_epi32(dest + i * idx_block, ~0, vs);
    }
     * /
}*/

void sub(NUM* a, NUM* b, NUM* dest, index_t length) {
    for(int i = 0; i < length; i++) dest[i] = a[i] - b[i];
}

void strassen(NUM* a, NUM* b, NUM* dest, unsigned int ld_size) {
    if(ld_size < LD_CUTOFF) {
        matrix_mul(a, b, dest, ld_size);
        return;
    }
    
    // if ld_size is 4, then we multiply two 16 by 16 matrices -> blocks  1 << 3 = 8 by 8 and have 1 << 6 = 64 elements each
    index_t block_size = 1 << (2 * (ld_size - 1));
    
    NUM* a11 = a;
    NUM* a12 = a + block_size;
    NUM* a21 = a + 2 * block_size;
    NUM* a22 = a + 3 * block_size;
    
    NUM* b11 = b;
    NUM* b12 = b + block_size;
    NUM* b21 = b + 2 * block_size;
    NUM* b22 = b + 3 * block_size;
    
    // TODO: see if efficiency increases when all malloc calls are joined into one
    NUM* left = malloc(block_size * sizeof(NUM));
    NUM* right = malloc(block_size * sizeof(NUM));
    
    NUM* m1 = malloc(block_size * sizeof(NUM)); // m1 = (a11 + a22) * (b11 + b22)
    add(a11, a22, left, block_size);
    add(b11, b22, right, block_size);
    strassen(left, right, m1, ld_size - 1);
    
    NUM* m2 = malloc(block_size * sizeof(NUM)); // m2 = (a21 + a22) * b11
    add(a21, a22, left, block_size);
    strassen(left, b11, m2, ld_size - 1);
    
    NUM* m3 = malloc(block_size * sizeof(NUM)); // m3 = a11 * (b12 - b22)
    sub(b12, b22, right, block_size);
    strassen(a11, right, m3, ld_size - 1);
    
    
    NUM* m4 = malloc(block_size * sizeof(NUM)); // m4 = a22 * (b21 - b11)
    sub(b21, b11, right, block_size);
    strassen(a22, right, m4, ld_size - 1);
    
    NUM* m5 = malloc(block_size * sizeof(NUM)); // (a11 + a12) * b22
    add(a11, a12, left, block_size);
    strassen(left, b22, m5, ld_size - 1);
    
    NUM* m6 = malloc(block_size * sizeof(NUM)); // (a21 - a11) * (b11 + b12)
    sub(a21, a11, left, block_size);
    add(b11, b12, right, block_size);
    strassen(left, right, m6, ld_size - 1);
    
    NUM* m7 = malloc(block_size * sizeof(NUM)); // (a12 - a22) * (b21 + b22)
    sub(a12, a22, left, block_size);
    add(b21, b22, right, block_size);
    strassen(left, right, m7, ld_size - 1);
    
    NUM *c11 = dest,
        *c12 = dest + block_size,
        *c21 = dest + 2 * block_size,
        *c22 = dest + 3 * block_size;
    
    // c11 = m1 + m4 - m5 + m7
    for(int i = 0; i < block_size; i++) {
        c11[i] = m1[i] + m4[i] - m5[i] + m7[i];
    }

    // c12 = m3 + m5
    for(int i = 0; i < block_size; i++) {
        c12[i] = m3[i] + m5[i];
    }
    
    // c21 = m2 + m4
    for(int i = 0; i < block_size; i++) {
        c21[i] = m2[i] + m4[i];
    }
    
    // c22 = m1 - m2 + m3 + m6
    for(int i = 0; i < block_size; i++) {
        c22[i] = m1[i] - m2[i] + m3[i] + m6[i];
    }
    
    free(left);
    free(right);
    free(m1);
    free(m2);
    free(m3);
    free(m4);
    free(m5);
    free(m6);
    free(m7);
}

int* random_array(int length, int seed) {
    srand(seed);
    int* result = malloc(length * sizeof(int));
    
    
    // printf("\nDEBUG: %d\n", debug++);
    
    for(int i = 0; i < length; i++) {
        result[i] = rand() % 100;
    }
    
    return result;
}

void compare_time(int ld_size) {
    int length = 1 << (2 * ld_size);
    printf("\nComparing time for %d x %d...", 1 << ld_size, 1 << ld_size);
    
    printf("\nInitializing matrices...");
    int* a = random_array(length, 1234);
    int* b = random_array(length, 4321);
    int* c1 = malloc(length * sizeof(int));
    int* c2 = malloc(length * sizeof(int));
    
    
    printf("\nPerforming Strassen Algorithm...");
    clock_t start = clock();
    strassen(a, b, c1, ld_size);
    printf("\nCPU clock time elapsed: %f", (double) (clock() - start) / CLOCKS_PER_SEC);
    
    printf("\nPerforming Classical Algorithm...");
    start = clock();
    matrix_mul(a, b, c2, ld_size);
    printf("\nCPU clock time elapsed: %f", (double) (clock() - start) / CLOCKS_PER_SEC);
    
    
    printf("\nPerforming Classical Rowwise Algorithm...");
    int* c3 = malloc(length * sizeof(int));
    start = clock();
    matrix_mul(a, b, c3, ld_size);
    printf("\nCPU clock time elapsed: %f", (double) (clock() - start) / CLOCKS_PER_SEC);
    free(c3);
    
    for(int i = 0; i < length; i++) {
        assert(c1[i] == c2[i]);
    }
     
    
    free(a);
    free(b);
    free(c1);
    //free(c2);
}

void print_matrix(int* matrix, int size) {
    for(int c = 0; c < size; c++) {
        printf("\n");
        for(int r = 0; r < size; r++) {
            printf("%d, ", matrix[MERGE(r, c)]);
        }
    }
}


int main() {
    int ld_size = 12;
    int length = 1 << (2 * ld_size);
    init_merge_cache(ld_size);
    
    for(int i = 6; i < 14; i++) {
        compare_time(i);
    }
    

    /*
    int* a = random_array(length, 1234);
    int* b = random_array(length, 4321);
    int* c1 = malloc(length * sizeof(int));
    
    // printf("DEBUG: %d\n", debug++);
    
    printf("\nDEBUG: Performing Strassen Algorithm\n");
    strassen(a, b, c1, ld_size);
    // print_matrix(c1, 1 << ld_size);
    
    
    // printf("DEBUG: %d\n", debug++);
    
    int* c2 = malloc(length * sizeof(int));
    
    printf("\nDEBUG: Performing Classical Algorithm\n");
    matrix_mul(a, b, c2, ld_size);
    
    // print_matrix(c2, 1 << ld_size);
    
    for(int i = 0; i < length; i++) {
        assert(c1[i] == c2[i]);
    }
    
    
    free(a);
    free(b);
    free(c1);
    free(c2);
    // printf("assertions worked\n");
    */
    free_merge_cache(ld_size);
    return 0;
}


