clear all
import delimited "data.csv", clear varnames(1)
summarize y x
reg y x i.g, robust
tabulate g
count
display "groups" 2
