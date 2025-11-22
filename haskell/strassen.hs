import Data.List

type Matrix = [[Int]]

add :: Matrix -> Matrix -> Matrix
add = (zipWith . zipWith) (+)

sub :: Matrix -> Matrix -> Matrix
sub = (zipWith . zipWith) (-)

times :: Matrix -> Matrix -> Matrix
times a b = [[sum $ zipWith (*) row column | column <- transpose b] | row <- a]

summ :: Matrix -> Int
summ = sum . (map sum)

unzipl :: [a] -> ([a], [a])
unzipl [] = ([], [])
unzipl (a : as) = let (x, y) = unzipr as in (a : x, y)

unzipr :: [a] -> ([a], [a])
unzipr [] = ([], [])
unzipr (a : as) = let (x, y) = unzipl as in (x, a : y)

zipl :: ([a], [a]) -> [a]
zipl ([], ys) = ys
zipl (x : xs, ys) = x : zipr (xs, ys)

zipr :: ([a], [a]) -> [a]
zipr (xs, []) = xs
zipr (xs, y : ys) = y : zipl (xs, ys)

unzipll :: Matrix -> ((Matrix, Matrix), (Matrix, Matrix))
unzipll as = let
    (xs, ys) = unzipl as
    in (unzip $ unzipl <$> xs, unzip $ unzipl <$> ys)

unziprr :: Matrix -> ((Matrix, Matrix), (Matrix, Matrix))
unziprr as = let
    (xs, ys) = unzipr as
    in (unzip $ unzipr <$> xs, unzip $ unzipr <$> ys)

zipll :: ((Matrix, Matrix), (Matrix, Matrix)) -> Matrix
zipll ((a11, a12), (a21, a22)) = zipl (zipl <$> zip a11 a12, zipl <$> zip a21 a22)

strassen :: Matrix -> Matrix -> Matrix
strassen [[a]] [[b]] = [[a * b]]
strassen as bs = let
    ((a11, a12), (a21, a22)) = unzipll as -- we split locally instead of blockwise as it makes more sense for linkedlist (otherwise we would need to calculate length..)
    ((b11, b12), (b21, b22)) = unzipll bs
    m1 = strassen (add a11 a22) (add b11 b22)
    m2 = strassen (add a21 a22) b11
    m3 = strassen a11 (sub b12 b22)
    m4 = strassen a22 (sub b21 b11)
    m5 = strassen (add a11 a12) b22
    m6 = strassen (sub a21 a11) (add b11 b12)
    m7 = strassen (sub a12 a22) (add b21 b22)
    c11 = add (add m1 m4) (sub m7 m5)
    c12 = add m3 m5
    c21 = add m2 m4
    c22 = add (sub m1 m2) (add m3 m6)
    in zipll ((c11, c12), (c21, c22))


zeroM :: Int -> Matrix
zeroM n = take n $ repeat (take n $ repeat 0)

idM :: Int -> Matrix
idM n = let zeros = repeat 0 in [take (i - 1) zeros ++ [1] ++ take (n - i) zeros | i <- [1 .. n]]

tests = [
    idM 4, 
    [
        [1,2,3,4],
        [3,4,5,6],
        [5,3,5,2],
        [3,5,2,5]],
    [
        [6,4,3,2],
        [5,4,3,2],
        [8,6,4,6],
        [6,4,7,3]],
    [
        [1,3,5,1],
        [6,2,7,2],
        [4,2,5,2],
        [5,2,5,2]]] :: [[[Int]]]

tests2 = [
    [[1, 0], [0, 0]],
    [[0, 1], [0, 0]]] :: [[[Int]]]