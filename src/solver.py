"""
Sudoku çözücü modülü.

Geri izleme (backtracking): boş hücreye uygun bir rakam konur, ilerlenir;
çıkmaza girilirse geri dönülüp sıradaki rakam denenir.
"""


def can_place(grid, row, col, num):
    """num rakamı bu hücreye konabilir mi? Konabilirse True döndürür."""
    for i in range(9):
        if grid[row][i] == num or grid[i][col] == num:   # Aynı satır veya sütun
            return False

    top, left = row // 3 * 3, col // 3 * 3               # 3x3 kutunun sol üst köşesi
    for r in range(top, top + 3):
        for c in range(left, left + 3):
            if grid[r][c] == num:
                return False
    return True


def find_empty(grid):
    """İlk boş hücrenin (satır, sütun) konumunu döndürür; boş hücre yoksa None."""
    for row in range(9):
        for col in range(9):
            if grid[row][col] == 0:
                return row, col
    return None


def solve(grid):
    """Tabloyu yerinde doldurur. Çözüm bulunursa True, yoksa False döndürür."""
    empty = find_empty(grid)
    if empty is None:
        return True                    # Boş hücre kalmadı, çözüldü

    row, col = empty
    for num in range(1, 10):
        if can_place(grid, row, col, num):
            grid[row][col] = num       # Dene
            if solve(grid):            # Gerisi çözülüyor mu?
                return True
            grid[row][col] = 0         # Çözülmedi, geri al
    return False                       # Hiçbir rakam olmadı, bir önceki hücreye dön


def find_conflicts(grid):
    """Aynı satır, sütun veya kutuda tekrar eden rakamların konumlarını döndürür."""
    conflicts = []
    for row in range(9):
        for col in range(9):
            num = grid[row][col]
            if num:
                grid[row][col] = 0     # Rakam kendisiyle çakışmasın
                if not can_place(grid, row, col, num):
                    conflicts.append((row, col))
                grid[row][col] = num
    return conflicts