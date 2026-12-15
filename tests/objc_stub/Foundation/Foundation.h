// Syntax-check stub (Linux only): declares the subset of Foundation used by qe. Not shipped.
#pragma once
#include <stdint.h>
#include <stddef.h>
typedef unsigned long NSUInteger;
typedef long NSInteger;
typedef double CFTimeInterval;
typedef signed char BOOL;
#define YES ((BOOL)1)
#define NO ((BOOL)0)
#define nil ((id)0)
@protocol NSObject
@end
__attribute__((objc_root_class))
@interface NSObject <NSObject>
+ (instancetype)alloc;
- (instancetype)init;
@end
@interface NSString : NSObject
+ (instancetype)stringWithUTF8String:(const char*)s;
@property(readonly) const char* UTF8String;
@end
@interface NSException : NSObject
@end
@interface NSError : NSObject
@property(readonly) NSString* localizedDescription;
@end
@interface NSDictionary : NSObject
@end
