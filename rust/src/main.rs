
#![feature(portable_simd)]

use std::simd::*;
use std::ops::Add;
use std::ops::Mul;
use rand::Rng;
use std::time::SystemTime;

fn main() {
    test_correctness_and_performance();
    // simd_test(); 
}


    
const CUTOFF : usize = 16;

pub fn test_correctness_and_performance() {
    let merge_cache = &calculate_merge_cache(CUTOFF);



    // test equivalence in specific sample
    {
        let size = 2;
        let u = z_traverse(size, vec![vec![1,0],vec![0,0]]);
        let v = z_traverse(size, vec![vec![0,1],vec![0,0]]);
        assert_eq!(strassen_multiply(size, &u, &v, merge_cache), z_multiply(size, &u, &v));
    }

    // performance comparison
    {
        let size = 4096;
        println!("Matrix size: {}", size);
        println!("Generating random matrices...");
        let u : Vec<i32> = vec![rand::thread_rng().gen_range(1..10); size * size];
        let v : Vec<i32> = vec![rand::thread_rng().gen_range(1..10); size * size];
        println!("Random Matrices generated");

        println!("Performing Strassen Algorithm");
        let now = SystemTime::now();
        let x = strassen_multiply(size, &u, &v, merge_cache);
        println!("Time elapsed: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis());

        /*
        println!("Performing z traversal multiplication");
        let now = SystemTime::now();
        let y = z_multiply(size, &u, &v);
        println!("Time elapsed: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis());
        assert_eq!(x, y);
        */
        
        /*
        println!("Performing cached z traversal multiplication");
        let now = SystemTime::now();
        let y = cached_z_multiply(size, &u, &v, &calculate_merge_cache(size));
        println!("Time elapsed: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis());
        assert_eq!(x, y);
        */
        

        println!("Performing blockwise multiplication");
        let now = SystemTime::now();
        let y = block_multiply(size, &u, &v, merge_cache);
        println!("Time elapsed: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis());
        assert_eq!(x, y);

        println!("Performing standard multiplication");
        let u1 = row_traverse(size, z_unzip(size, &u));
        let v1 = row_traverse(size, z_unzip(size, &v));
        let now = SystemTime::now();
        let y = multiply(size, &u1, &v1);
        println!("Time elapsed: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis());
        assert_eq!(x, y);

        /*
        println!("Performing standard multiplication with transposition");
        let u1 = row_traverse(size, z_unzip(size, &u));
        let v1 = row_traverse(size, z_unzip(size, &v));
        let now = SystemTime::now();
        let z = multiply_transposed(size, &u1, &v1);
        println!("Time elapsed: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis());
        assert_eq!(x, z);
        */

    }
}


pub fn multiply(size : usize, a : &[i32], b : &[i32]) -> Vec<i32> {
    let mut c = vec![0; size * size];
    for i in 0 .. size {
        for j in 0 .. size {
            for k in 0 .. size {
                c[i * size + k] = c[i * size + k] + a[i * size + j] * b[j * size + k];
            }
        }
    }
    return c;
}

pub fn row_traverse(size : usize, a : Vec<Vec<i32>>) -> Vec<i32> {
    let mut c = vec![0; size * size];
    for i in 0 .. size {
        for j in 0 .. size {
            c[i * size + j] = a[i][j];
        }
    }
    return c;
}

pub fn z_traverse(size : usize, a : Vec<Vec<i32>>) -> Vec<i32> {
    let mut c = vec![0; size * size];
    for i in 0 .. size {
        for j in 0 .. size {
            c[merge(i, j)] = a[i][j];
        }
    }
    return c;
}


pub fn z_unzip(size : usize, a : &[i32]) -> Vec<Vec<i32>> {
    let mut c = vec![vec![0; size]; size];
    for i in 0 .. size {
        for j in 0 .. size {
            c[i][j] = a[merge(i, j)];
        }
    }
    return c;
}

/*
fn print_matrix(size : usize, a : Vec<Vec<i32>>) {
    for r in 0 .. size {
        for c in 0 .. size {
            print!("{} ", a[r][c]);
        }
        println!();
    }
}
*/

// extract two numbers from the binary digits of one in an interleaved way: 1100110 -> (1010, 101)
pub fn decompose(mut n : usize) -> (usize, usize) {
    let (mut a, mut b) = (0, 0);
    let mut e = 1;
    while n > 0 {
        b = b + (n % 2) * e;
        a = a + ((n >> 1) % 2) * e;
        n = n >> 2;
        e = e << 1;
    }
    return (a, b);
}

// merges the two numbers (0b111000, 0b000111) -> 0b101010010101
pub fn merge(mut a : usize, mut b : usize) -> usize {
    let mut c : usize = 0;
    let mut e = 1;
    while a > 0 || b > 0 {
        c = c + e * (b % 2) + 2 * e * (a % 2);
        a = a >> 1;
        b = b >> 1;
        e = e << 2;
    }
    return c;
}


#[test]
fn test_z_decomposition() {
    // test whether z decomposition of numbers works
    for i in 0 .. 256 {
        let (a, b) = decompose(i);
        assert_eq!(merge(a, b), i);
    }
}


// size = n * n
pub fn strassen_multiply(size : usize, a : &[i32], b : &[i32], merge_cache : &[usize]) -> Vec<i32> {
    if size < CUTOFF {
        return z_multiply(size, a, b);
    } else if size == CUTOFF {
        return cached_z_multiply(size, a, b, merge_cache);
    } else {
        let sub_size = size / 2;
        let block_size = sub_size * sub_size;
        let (a11, a12, a21, a22) = (
            &a[0 .. block_size], 
            &a[block_size .. 2 * block_size], 
            &a[2 * block_size .. 3 * block_size], 
            &a[3 * block_size .. 4 * block_size]
        );
        let (b11, b12, b21, b22) = (
            &b[0 .. block_size],
            &b[block_size .. 2 * block_size],
            &b[2 * block_size .. 3 * block_size],
            &b[3 * block_size .. 4 * block_size]
        );
        let m1 = strassen_multiply(sub_size, &vector_sum(block_size, a11, a22), &vector_sum(block_size, b11, b22), merge_cache);
        let m2 = strassen_multiply(sub_size, &vector_sum(block_size, a21, a22), &b11, merge_cache);
        let m3 = strassen_multiply(sub_size, &a11, &vector_difference(block_size, b12, b22), merge_cache);
        let m4 = strassen_multiply(sub_size, a22, &vector_difference(block_size, b21, b11), merge_cache);
        let m5 = strassen_multiply(sub_size, &vector_sum(block_size, a11, a12), b22, merge_cache);
        let m6 = strassen_multiply(sub_size, &vector_difference(block_size, a21, a11), &vector_sum(block_size, b11, b12), merge_cache);
        let m7 = strassen_multiply(sub_size, &vector_difference(block_size, a12, a22), &vector_sum(block_size, b21, b22), merge_cache);
        let (c11, c12, c21, c22) = (
            vector_sum(block_size, &vector_sum(block_size, &m1, &vector_difference(block_size, &m4, &m5)), &m7),
            vector_sum(block_size, &m3, &m5),
            vector_sum(block_size, &m2, &m4),
            vector_sum(block_size, &vector_sum(block_size, &m3, &vector_difference(block_size, &m1, &m2)), &m6)
        );
        return [c11, c12, c21, c22].concat();
    }
}

#[test]
    //test if algorithms are equivalent for small sample
fn test_strassen_correctness() {
        let size = 4;
        let u = vec![1,2,3,4,5,6,3,34,2,2,1,1,23,3,5,6];
        let v = vec![543,1,3,1,4,2,1,3,1,6,4,3,2,3,4,6];
        assert_eq!(strassen_multiply(size, &u, &v, &calculate_merge_cache(CUTOFF)), z_multiply(size, &u, &v));
}

#[test]
    // test equivalence in specific sample
fn test_strassen_correctness_2() {
    let size = 2;
    let u = [1,0,0,0];
    let v = [1,0,0,0];
    assert_eq!(strassen_multiply(size, &u, &v, &calculate_merge_cache(CUTOFF)), z_multiply(size, &u, &v));
}

pub fn block_multiply(size : usize, a : &[i32], b : &[i32], merge_cache : &[usize]) -> Vec<i32> {
    if size <= CUTOFF {
        return cached_z_multiply(size, a, b, merge_cache);
    } else {
        let sub_size = size / 2;
        let block_size = sub_size * sub_size;
        let (a11, a12, a21, a22) = (
            &a[0 .. block_size], 
            &a[block_size .. 2 * block_size], 
            &a[2 * block_size .. 3 * block_size], 
            &a[3 * block_size .. 4 * block_size]
        );
        let (b11, b12, b21, b22) = (
            &b[0 .. block_size],
            &b[block_size .. 2 * block_size],
            &b[2 * block_size .. 3 * block_size],
            &b[3 * block_size .. 4 * block_size]
        );
        
        /*let mut c = vec![0; size * size];
        let (c1, c2) = c.split_at_mut(2 * block_size); // get multiple mutable references to write the computed subresults into. possible more efficient than concatenation (nevermind, turned out to be wrong)
        let (c11, c12) = c1.split_at_mut(block_size);
        let (c21, c22) = c2.split_at_mut(block_size);
        vector_sum_mut(block_size, &strassen_multiply(sub_size, a11, b11), &strassen_multiply(sub_size, a12, b21), c11);
        vector_sum_mut(block_size, &strassen_multiply(sub_size, a11, b12), &strassen_multiply(sub_size, a12, b22), c12);
        vector_sum_mut(block_size, &strassen_multiply(sub_size, a21, b11), &strassen_multiply(sub_size, a22, b21), c21);
        vector_sum_mut(block_size, &strassen_multiply(sub_size, a21, b12), &strassen_multiply(sub_size, a22, b22), c22);*/

        
        let c11 = vector_sum(block_size, &block_multiply(sub_size, a11, b11, merge_cache), &block_multiply(sub_size, a12, b21, merge_cache));
        let c12 = vector_sum(block_size, &block_multiply(sub_size, a11, b12, merge_cache), &block_multiply(sub_size, a12, b22, merge_cache));
        let c21 = vector_sum(block_size, &block_multiply(sub_size, a21, b11, merge_cache), &block_multiply(sub_size, a22, b21, merge_cache));
        let c22 = vector_sum(block_size, &block_multiply(sub_size, a21, b12, merge_cache), &block_multiply(sub_size, a22, b22, merge_cache));

        return [c11, c12, c21, c22].concat();
    }
}

pub fn cached_z_multiply(size : usize, a : &[i32], b : &[i32], merge_cache : &[usize]) -> Vec<i32> { // a lot faster than z_multiply
    let mut c = vec![0; size * size];
    for i in 0 .. size {
        for j in 0 .. size {
            for k in 0 .. size {
                c[merge_cache[i * size + k]] = c[merge_cache[i * size + k]] + a[merge_cache[i * size + j]] * b[merge_cache[j * size + k]];
            }
        }
    }
    return c;
}

pub fn calculate_merge_cache(size : usize) -> Vec<usize> {
    let mut merge_cache = vec![0; size * size];
    for i in 0 .. size {
        for j in 0 .. size {
            merge_cache[i * size + j] = merge(i, j);
        }
    }
    return merge_cache;
}

pub fn z_multiply(size : usize, a : &[i32], b : &[i32]) -> Vec<i32> { // really slow for some reason (probably caching)
    let mut c = vec![0; size * size];
    for i in 0 .. size {
        for j in 0 .. size {
            for k in 0 .. size {
                c[merge(i, k)] = c[merge(i, k)] + a[merge(i, j)] * b[merge(j, k)];
            }
        }
    }
    return c;
}

pub fn vector_sum(size : usize, a : &[i32], b : &[i32]) -> Vec<i32> {
    let mut c = vec![0; size];
    for i in 0 .. size {
        c[i] = a[i] + b[i];
    }
    return c;
}

pub fn vector_sum_mut(size : usize, a : &[i32], b : &[i32], c : &mut [i32]) {
    for i in 0 .. size {
        c[i] = a[i] + b[i];
    }
}

pub fn vector_difference(size : usize, a : &[i32], b : &[i32]) -> Vec<i32> {
    let mut c = vec![0; size];
    for i in 0 .. size {
        c[i] = a[i] - b[i];
    }
    return c;
}

pub fn multiply_transposed(size : usize, a : &[i32], b : &[i32]) -> Vec<i32> { // not actually faster than regular multiplication for some reason
    let mut c = vec![0; size * size];
    let mut bt = vec![0; size * size];
    
    for i in 0 .. size {
        for j in 0 .. size {
            bt[i * size + j] = b[j * size + i];
        }
    }

    for i in 0 .. size {
        for j in 0 .. size {
            for k in 0 .. size {
                c[i * size + j] = c[i * size + j] + a[i * size + k] * bt[j * size + k];
            }
        }
    }

    return c;
}






pub fn simd_test() { // clippy, structopt
    const size : usize = 64;
    let LOOPS : usize = 100_000_00;

        
    
    let now = SystemTime::now();
    let mut s = 0;
    let a = vec![1; size * LOOPS];
    let b = vec![2; size * LOOPS];

    let x : Simd<i32, size> = Simd::from_slice(&a[0 .. size]);
    let y : Simd<i32, size> = Simd::from_slice(&b[0 .. size]);
    
    
    for i in 0 .. LOOPS {
        let z  : Simd<i32, size> = x.mul(y);
        s = s + z.reduce_sum();
    }
    println!("Time elapsed (SIMD): {}, sum: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis(), s);

    let a = vec![1; size];
    let b = vec![2; size];

    let mut c = vec![0; size];
    let now = SystemTime::now();
    let mut sum = 0;
    for j in 0 .. LOOPS {
        let a = vec![1; size];
        let b = vec![2; size];
        for i in 0 .. size {
            c[i] = a[i] * b[i];
        }
        
        for i in 0 .. size {
            sum = sum + c[i];
        }
    }
    
    println!("Time elapsed (Standard): {}, sum: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis(), sum);


    /*
    println!("Comparing matrix multiplication");
    const SIZE : usize = Lanes;
    let a = [1; SIZE * SIZE];
    let b = [4; SIZE * SIZE];

    let LOOPS = 100_000;

    let now = SystemTime::now();

    let mut rows_a = [Simd::from_array([0; SIZE]); SIZE];
    let mut cols_b =  [Simd::from_array([0; SIZE]); SIZE];

    for i in 0 .. SIZE {
        rows_a[i] = Simd::from_slice(&a[i * SIZE .. (i + 1) * SIZE]);
        cols_b[i] = Simd::from_slice(&b[i * SIZE .. (i + 1) * SIZE]); // not correct but doesnt matter
    }

    let mut s = 0;
    for i in 0 .. LOOPS {
        s = s + simd_matrix_mul(&rows_a, &cols_b)[i % (SIZE * SIZE)];
    }
    println!("Time elapsed: {}, sum: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis(), s);


    let now = SystemTime::now();
    let mut s = 0;
    for i in 0 .. LOOPS {
        s = s + &multiply(SIZE, &a, &b)[i % (SIZE * SIZE)];
    }
    println!("Time elapsed: {}, sum: {}", now.elapsed().expect("couldn't fetch elapsed time").as_millis(), s);
    */
}

const Lanes : usize = 64; // best speedup for matrix mul
const SIZE : usize = Lanes;

fn simd_add(a : Simd<i32, Lanes>, b : Simd<i32, Lanes>) -> Simd<i32, Lanes> {
    return a + b;
}

type RowBlock = [Simd<i32, Lanes>; Lanes];

type ColBlock = [Simd<i32, Lanes>; Lanes];

// 64 x 64 matrices
fn simd_matrix_mul(rows_a : &RowBlock, cols_b : &RowBlock) -> Vec<i32> {
    
    let mut c = vec![0; SIZE * SIZE];

    for i in 0 .. SIZE {
        for j in 0 .. SIZE {
            c[i * SIZE + j] = (rows_a[i] * cols_b[j]).reduce_sum();
        }
    }

    return c;
}

fn add(a : &RowBlock, b : &RowBlock) -> RowBlock {
    let mut c = [Simd::from_array([0; SIZE]); SIZE];
    for i in 0 .. SIZE {
        c[i] = a[i] + b[i];
    }
    return c;
}

fn mul(a : &RowBlock, b : &ColBlock) -> RowBlock {
    let mut c = [Simd::from_array([0; SIZE]); SIZE];
    for i in 0 .. SIZE {
        let mut row = [0; SIZE];
        for j in 0 .. SIZE {
            row[j] = (a[i] * b[j]).reduce_sum();
        }
        c[i] = Simd::from_array(row);
    }
    return c;
}

fn z_traverse_blockwise(size : usize, a : &[i32]) -> Vec<RowBlock> {
    let mut c = vec![[Simd::from_array([0; SIZE]); SIZE]; (size * size) / (SIZE * SIZE)];
    for i in 0 .. size {
        for j in 0 .. (size / SIZE) {
            let c_index = merge(i / SIZE, j);
            c[c_index][i % SIZE] = Simd::from_slice(&a[i * size .. (i + 1) * size]);
        }
    }
    return c;
}

/*
pub fn simd_block_multiply(size : usize, block_size : usize, a : &[i32], b : &[i32]) -> Vec<i32> {
    let a_blocks = z_traverse_blockwise(size, a);
    let b_blocks = z_traverse_blockwise(size, b);

        return 
}*/