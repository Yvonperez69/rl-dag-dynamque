from typing import Union
import math

def is_prime(n: Union[int, float]) -> bool:
    """Check if a number is prime using the square-root style primality test.

    Args:
        n (Union[int, float]): The input integer to check for primality.

    Returns:
        bool: True if the number is prime, False otherwise.
    """
    # Check if n is an integer
    if not isinstance(n, int) and not isinstance(n, float):
        raise TypeError("Input must be a numeric type.")

    # Numbers less than 2 are not prime
    if n < 2:
        return False

    # Start checking from 2, the smallest prime number
    i = 2

    # Only need to check up to the square root of n
    while i <= math.sqrt(n):
        # If n is divisible by any number in this range, it's not prime
        if n % i == 0:
            return False
        # Increment the counter for the next iteration
        i += 1

    # If we've checked all possible divisors and found none, n is prime
    return True